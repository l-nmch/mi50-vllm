// libcar3.c — Custom All-Reduce for 4x MI50 (gfx906) over PCIe P2P, with a TORCH-STORE init path.
//
// Why v3: v2 built its shared state before fork() and inherited it. That cannot work in vLLM, whose TP
// workers start independently. v3 exposes a staged API so Python can drive the exchange:
//
//   car_stage_alloc(rank, world, max_bytes)   allocate workspace on this rank's device, export its IPC handle
//   car_get_handle(out64)                     copy my 64-byte handle out
//   car_open_peers(blob, world)               import peers from a world*64-byte blob (built by all_gather_object)
//   car_flags_map(name)                       shm_open + mmap a /dev/shm file (NO registration yet)
//   car_flags_register()                      hipHostRegister + hipGetDevicePointer for THIS process
//   car_stage_finish()                        counter, staging, stream; marks the rank ready
//
// The caller must serialise car_flags_register() across ranks (a loop of torch.distributed.barrier() with
// "if rank == i: register()"): concurrent hipHostRegister of the same physical pages is a known AMD KFD
// page-table-locking deadlock, and we hit it for real.
//
// Data path: flags in host-registered memory, publish/poll with system-scope atomics, and the data copies
// MUST be graph nodes (stream ordering leaves the reader's L2 stale - the kernel reads zeros for peers while
// the host reads the correct bytes). Verified: 2560/2560 fp16 values correct on 4 processes.
#define _GNU_SOURCE
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define CAR_MAX_RANKS 8
#define CAR_NDEV      4
#ifndef CAR_SLOTS
#define CAR_SLOTS     4      // override with -DCAR_SLOTS=N for diagnostics
#endif
#define CAR_MAX_PLANS 256   // vLLM asks for many distinct payload sizes x 4 slots
#define CAR_HANDLE_SZ 64

#ifdef __cplusplus
#define CAR_EXPORT extern "C"
#else
#define CAR_EXPORT
#endif

typedef struct { size_t bytes; int slot; hipGraph_t graph; hipGraphExec_t exec;
                 hipGraphNode_t n_in, n_out; } car_plan_t;

static struct {
    int rank, world, inited, poisoned, staged;
    size_t max_bytes, out_off;
    char* ws;
    char* base[CAR_MAX_RANKS];
    char** d_inbox;
    long long* flags_host;
    long long* flags_dev;
    unsigned* counter;
    char* staging;
    hipStream_t s;
    hipIpcMemHandle_t my_handle;
    car_plan_t plans[CAR_MAX_PLANS];
    int nplans, next_slot;
    unsigned calls;
    int plan_warned;
    size_t devflag_off;
} g;

// Runs AFTER car_reduce. Kernel completion is a grid-wide guarantee, so publishing from here means
// every block of the reduce has finished reading the peer inboxes.
__global__ void car_publish(long long* flags, unsigned* counter, int rank)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned seq = counter[0];
    __hip_atomic_store((unsigned long long*)&flags[CAR_NDEV + rank],
                       (unsigned long long)(seq + 1u),
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    counter[0] = seq + 1u;
}

__global__ void car_noop(int* p) { if (p) p[0] = 1; }


// ---------------------------------------------------------------------------------------------
// forward declarations: this helper is defined before the kernel bodies it references
__global__ void car_acquire(long long* flags, unsigned* counter, int rank, int slots);
__global__ void car_reduce(char* const* inbox, long long* flags, unsigned* counter,
                           char* out, int bytes, int rank, int slots, int baked_slot);
__global__ void car_publish(long long* flags, unsigned* counter, int rank);

// Add one complete collective (acquire -> N peer copies -> reduce -> publish) into an EXISTING graph,
// chained onto the given dependency nodes. Used by the capture path to inject real nodes into the graph
// torch is currently capturing, which avoids the nested-child-graph ordering question entirely.
typedef struct {
    void* args[8];
    char** inbox; long long* flags; unsigned* counter; char* out;
    int bytes; int rank; int slots; int slot;
} car_node_args_t;

static car_node_args_t* car_alloc_args(void) {
    // never freed: graph nodes copy their parameters at add time, but keeping the storage alive for the
    // process removes any doubt (a few dozen bytes per collective).
    return (car_node_args_t*)calloc(1, sizeof(car_node_args_t));
}

static int car_add_collective(hipGraph_t gph, const hipGraphNode_t* deps, size_t ndeps,
                              size_t bytes, int slot, void* src, void* dst,
                              hipGraphNode_t* out_last)
{
    car_node_args_t* k = car_alloc_args();
    if (!k) return -60;
    k->inbox = g.d_inbox; k->flags = g.flags_dev; k->counter = g.counter;
    k->out = (char*)(dst ? dst : (g.ws + g.out_off)); k->bytes = (int)bytes; k->rank = g.rank;
    k->slots = CAR_SLOTS; k->slot = slot;

    // acquire
    static int rank_s, slots_s;
    rank_s = g.rank; slots_s = CAR_SLOTS;
    void* aq[4] = { &k->flags, &k->counter, &rank_s, &slots_s };
    hipKernelNodeParams akp = {}; akp.func = (void*)car_acquire;
    akp.gridDim = dim3(1); akp.blockDim = dim3(32); akp.kernelParams = aq;
    hipGraphNode_t A;
    if (hipGraphAddKernelNode(&A, gph, deps, ndeps, &akp) != hipSuccess) return -61;

    // one peer copy per rank, depending on the acquire
    hipGraphNode_t* M = (hipGraphNode_t*)calloc(g.world, sizeof(hipGraphNode_t));
    if (!M) return -60;
    for (int dst = 0; dst < g.world; ++dst) {
        char* dp = g.base[dst] + ((size_t)slot * g.world + g.rank) * bytes;
        if (hipGraphAddMemcpyNode1D(&M[dst], gph, &A, 1, dp, (char*)(src ? src : g.staging), bytes,
                                    hipMemcpyDeviceToDevice) != hipSuccess) { free(M); return -62; }
    }

    // reduce
    void* rd[8] = { &k->inbox, &k->flags, &k->counter, &k->out,
                    &k->bytes, &k->rank, &k->slots, &k->slot };
    hipKernelNodeParams rkp = {}; rkp.func = (void*)car_reduce;
    rkp.gridDim = dim3(8); rkp.blockDim = dim3(256); rkp.kernelParams = rd;
    hipGraphNode_t K;
    if (hipGraphAddKernelNode(&K, gph, M, g.world, &rkp) != hipSuccess) { free(M); return -63; }
    free(M);

    // no publish node: car_reduce's last-block epilogue publishes on completion
    *out_last = K;
    return 0;
}


// ---------------------------------------------------------------------------------------------
// EXPERIMENT (round-19): does a kernel push into a PEER's device memory land, when the reader is a
// SEPARATE kernel launched afterwards on the same stream? That is the only completion mechanism we can
// rely on cheaply (kernel completion flushes the sender's L2 - the same guarantee SDMA gives us today).
// The flag-based variants were abandoned: neither atomic nor plain stores to peer device memory were
// ever observed by the reader.
__global__ void pf_push(char* dst, const char* src, int bytes)
{
    const int n = bytes / 16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
}

__global__ void pf_reduce(char* const* inbox, char* out, int bytes, int rank, int slot)
{
    const int n = bytes / 16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int src = 0; src < CAR_NDEV; ++src) {
            if (src == rank) continue;          // this experiment does not push to self
            uint4 v = reinterpret_cast<const uint4*>(inbox[rank] + ((size_t)slot * CAR_NDEV + src) * bytes)[i];
            const __half* h = reinterpret_cast<const __half*>(&v);
            for (int k = 0; k < 8; ++k) acc[k] += __half2float(h[k]);
        }
        uint4 o; __half* oh = reinterpret_cast<__half*>(&o);
        for (int k = 0; k < 8; ++k) oh[k] = __float2half(acc[k]);
        reinterpret_cast<uint4*>(out)[i] = o;
    }
}

// it: iteration index. The caller varies src each iteration, and the slot rotates, so stale data from a
// previous iteration cannot produce a correct sum by accident.
CAR_EXPORT int car_pushpull_test(const void* src, void* dst, size_t bytes, int it)
{
    if (!g.inited) return -20;
    if (bytes > g.max_bytes) return -21;
    hipStream_t st = g.s;
    const int slot = it % CAR_SLOTS;
    if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;
    for (int p = 0; p < g.world; ++p) {
        if (p == g.rank) continue;
        char* peer_slot = g.base[p] + ((size_t)slot * g.world + g.rank) * bytes;
        pf_push<<<2, 256, 0, st>>>(peer_slot, g.staging, (int)bytes);
    }
    pf_reduce<<<2, 256, 0, st>>>((char* const*)g.d_inbox, (char*)dst, (int)bytes, g.rank, slot);
    return hipStreamSynchronize(st) == hipSuccess ? 0 : -23;
}

// slot protection: runs BEFORE the copies so a slot is provably free when we write it
__global__ void car_acquire(long long* flags, unsigned* counter, int rank, int slots)
{
    const long long gen = (long long)counter[0] + 1;
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (gen <= slots) return;
    for (int p = 0; p < CAR_NDEV; ++p) {
        if (p == rank) continue;
        long spins = 0;
        while (__hip_atomic_load((unsigned long long*)&flags[CAR_NDEV + p],
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
               < (unsigned long long)(gen - slots)) {
            if (++spins > 60000000L) { counter[1] = 1; return; }
            __builtin_amdgcn_s_sleep(2);
        }
    }
}

// the reduce: EVERY block waits for the peers' publish (a block barrier is not a grid barrier)
__global__ void car_reduce(char* const* inbox, long long* flags, unsigned* counter,
                           char* out, int bytes, int rank, int slots, int baked_slot)
{
    const int nvec = bytes / 16;
    const unsigned seq = counter[0];
    const int s = baked_slot;      // which ranked slot to read; baked into the plan / capture
    const long long gen = (long long)seq + 1;

    if (blockIdx.x == 0 && threadIdx.x == 0)
        __hip_atomic_store((unsigned long long*)&flags[rank], (unsigned long long)gen,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    if (threadIdx.x == 0) {                       // every block polls: these reads need all four sources
        for (int p = 0; p < CAR_NDEV; ++p) {
            if (p == rank) continue;
            long spins = 0;
            while (__hip_atomic_load((unsigned long long*)&flags[p],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
                   < (unsigned long long)gen) {
                if (++spins > 60000000L) { counter[1] = 2; return; }
                __builtin_amdgcn_s_sleep(2);
            }
        }
    }
    __syncthreads();

    const int per = (nvec + gridDim.x - 1) / gridDim.x;
    const int v0 = blockIdx.x * per;
    const int v1 = (v0 + per < nvec) ? (v0 + per) : nvec;
    for (int i = v0 + threadIdx.x; i < v1; i += blockDim.x) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int src = 0; src < CAR_NDEV; ++src) {
            uint4 v = reinterpret_cast<const uint4*>(inbox[rank] + ((size_t)s*CAR_NDEV + src)*bytes)[i];
            const __half* h = reinterpret_cast<const __half*>(&v);
            for (int k = 0; k < 8; ++k) acc[k] += __half2float(h[k]);
        }
        uint4 o; __half* oh = reinterpret_cast<__half*>(&o);
        for (int k = 0; k < 8; ++k) oh[k] = __float2half(acc[k]);
        reinterpret_cast<uint4*>(out)[i] = o;
    }
    // LAST-BLOCK-ARRIVAL EPILOGUE: instead of a separate publish kernel (an extra graph node per
    // collective), each block increments a monotonic done-counter once it has finished its slice of
    // reads. The block that observes the final count for this generation publishes the free flag and
    // advances the generation. Structurally correct: no block can publish before every block has
    // finished reading, no block ever waits, and it is graph/capture safe.
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned target = (unsigned)((gen * (long long)gridDim.x) - 1);
        const unsigned done = atomicAdd(&counter[2], 1u);
        if (done == target) {
            __hip_atomic_store((unsigned long long*)&flags[CAR_NDEV + rank], (unsigned long long)gen,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            counter[0] = seq + 1u;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// staged init API
CAR_EXPORT int car_stage_alloc(int rank, int world, size_t max_bytes) {
    g.rank = rank; g.world = world; g.max_bytes = max_bytes;
    g.out_off = ((size_t)CAR_SLOTS * CAR_MAX_RANKS * max_bytes + 255) & ~(size_t)255;

    if (hipSetDevice(rank) != hipSuccess) return -1;
    for (int b = 0; b < world; ++b) {
        if (b == rank) continue;
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, rank, b) != hipSuccess || !can) return -2;
        hipError_t e = hipDeviceEnablePeerAccess(b, 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) return -3;
    }

    const size_t ws_bytes = g.out_off + max_bytes;
    g.devflag_off = ws_bytes;              // 4 KB of device flags, IPC-exported like the rest
    if (hipMalloc((void**)&g.ws, ws_bytes + 4096) != hipSuccess) return -5;
    if (hipMemset(g.ws, 0, ws_bytes + 4096) != hipSuccess) return -5;
    if (hipIpcGetMemHandle(&g.my_handle, g.ws) != hipSuccess) return -6;
    g.base[rank] = g.ws;
    g.staged = 1;
    return 0;
}

CAR_EXPORT int car_get_handle(char* out64) {
    if (!g.staged) return -50;
    memcpy(out64, &g.my_handle, CAR_HANDLE_SZ);
    return 0;
}

CAR_EXPORT int car_open_peers(const char* blob, int world) {
    if (!g.staged) return -50;
    for (int p = 0; p < world; ++p) {
        if (p == g.rank) { g.base[p] = g.ws; continue; }
        hipIpcMemHandle_t h;
        memcpy(&h, blob + (size_t)p * CAR_HANDLE_SZ, CAR_HANDLE_SZ);
        hipError_t e = hipIpcOpenMemHandle((void**)&g.base[p], h, hipIpcMemLazyEnablePeerAccess);
        if (e != hipSuccess) {
            fprintf(stderr, "car r%d: open peer %d failed: %s\n", g.rank, p, hipGetErrorString(e));
            return -8;
        }
    }
    return 0;
}

CAR_EXPORT int car_flags_map(const char* name) {
    int fd = shm_open(name, O_CREAT | O_RDWR, 0600);
    if (fd < 0) { perror("shm_open flags"); return -9; }
    struct stat st;
    if (fstat(fd, &st) != 0) return -9;
    if (st.st_size < 4096 && ftruncate(fd, 4096) != 0) return -9;
    g.flags_host = (long long*)mmap(nullptr, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    if (g.flags_host == MAP_FAILED) { perror("mmap flags"); return -9; }
    close(fd);
    return 0;
}

CAR_EXPORT int car_flags_register(void) {
    if (!g.flags_host) return -51;
    if (hipHostRegister(g.flags_host, 4096, hipHostRegisterMapped) != hipSuccess) return -10;
    void* fdev = nullptr;
    if (hipHostGetDevicePointer(&fdev, g.flags_host, 0) != hipSuccess) return -10;
    g.flags_dev = (long long*)fdev;
    return 0;
}

CAR_EXPORT int car_stage_finish(void) {
    if (!g.staged || !g.flags_dev) return -52;
    if (g.rank == 0) memset(g.flags_host, 0, 4096);      // zero the flags exactly once
    if (hipMalloc((void**)&g.d_inbox, g.world * sizeof(char*)) != hipSuccess) return -11;
    if (hipMemcpy(g.d_inbox, g.base, g.world * sizeof(char*), hipMemcpyHostToDevice) != hipSuccess) return -11;
    if (hipMalloc((void**)&g.counter, 64) != hipSuccess) return -11;
    if (hipMemset(g.counter, 0, 64) != hipSuccess) return -11;
    if (hipMalloc((void**)&g.staging, g.max_bytes) != hipSuccess) return -11;
    if (hipStreamCreate(&g.s) != hipSuccess) return -11;
    g.next_slot = 0; g.calls = 0;
    g.inited = 1;
    return 0;
}

// ---------------------------------------------------------------------------------------------
static car_plan_t* car_get_plan(size_t bytes, int slot) {
    for (int i = 0; i < g.nplans; ++i)
        if (g.plans[i].bytes == bytes && g.plans[i].slot == slot) return &g.plans[i];
    if (g.nplans == CAR_MAX_PLANS) return nullptr;

    car_plan_t* pl = &g.plans[g.nplans];
    memset(pl, 0, sizeof(*pl));
    pl->bytes = bytes; pl->slot = slot;
    if (hipGraphCreate(&pl->graph, 0) != hipSuccess) return nullptr;

    static char** ka_inbox; static long long* ka_flags; static unsigned* ka_counter;
    static char* ka_out; static int ka_bytes, ka_rank, ka_slots;
    static int ka_slot_v[CAR_MAX_PLANS];
    static void* aqargs[4];
    static void* rdargs[1][8];
    ka_inbox = g.d_inbox; ka_flags = g.flags_dev; ka_counter = g.counter;
    ka_out = g.ws + g.out_off;
    ka_bytes = (int)bytes; ka_rank = g.rank; ka_slots = CAR_SLOTS;
    aqargs[0] = &ka_flags; aqargs[1] = &ka_counter; aqargs[2] = &ka_rank; aqargs[3] = &ka_slots;
    ka_slot_v[g.nplans] = slot;
    rdargs[0][0] = &ka_inbox; rdargs[0][1] = &ka_flags; rdargs[0][2] = &ka_counter;
    rdargs[0][3] = &ka_out;   rdargs[0][4] = &ka_bytes; rdargs[0][5] = &ka_rank;
    rdargs[0][6] = &ka_slots; rdargs[0][7] = &ka_slot_v[g.nplans];

    hipKernelNodeParams akp = {}; akp.func = (void*)car_acquire;
    akp.gridDim = dim3(1); akp.blockDim = dim3(32); akp.kernelParams = aqargs;
    hipGraphNode_t A;
    if (hipGraphAddKernelNode(&A, pl->graph, nullptr, 0, &akp) != hipSuccess) return nullptr;

    hipGraphNode_t M[CAR_MAX_RANKS];
    for (int dst = 0; dst < g.world; ++dst) {
        char* dp = g.base[dst] + ((size_t)slot * g.world + g.rank) * bytes;
        if (hipGraphAddMemcpyNode1D(&M[dst], pl->graph, &A, 1, dp, g.staging, bytes,
                                    hipMemcpyDeviceToDevice) != hipSuccess) return nullptr;
    }
    hipKernelNodeParams rkp = {}; rkp.func = (void*)car_reduce;
    rkp.gridDim = dim3(8); rkp.blockDim = dim3(256); rkp.kernelParams = rdargs[0];
    hipGraphNode_t K;
    if (hipGraphAddKernelNode(&K, pl->graph, M, g.world, &rkp) != hipSuccess) return nullptr;

#ifdef CAR_SEPARATE_PUBLISH
    // legacy: separate publish kernel (kept only for A/B; the epilogue above supersedes it)
    static long long* pa_flags; static unsigned* pa_counter; static int pa_rank;
    static void* pargs[3];
    pa_flags = g.flags_dev; pa_counter = g.counter; pa_rank = g.rank;
    pargs[0] = &pa_flags; pargs[1] = &pa_counter; pargs[2] = &pa_rank;
    hipKernelNodeParams pkp = {}; pkp.func = (void*)car_publish;
    pkp.gridDim = dim3(1); pkp.blockDim = dim3(32); pkp.kernelParams = pargs;
    hipGraphNode_t P;
    if (hipGraphAddKernelNode(&P, pl->graph, &K, 1, &pkp) != hipSuccess) return nullptr;
#endif
    if (hipGraphInstantiate(&pl->exec, pl->graph, nullptr, nullptr, 0) != hipSuccess) return nullptr;
    g.nplans++;
    return pl;
}

static int car_poison_check(void) {
    unsigned code = 0;
    if (hipMemcpy(&code, g.counter + 1, sizeof(code), hipMemcpyDeviceToHost) != hipSuccess) return -40;
    if (code == 0) return 0;
    g.poisoned = 1;
    return (code == 1) ? -41 : -42;
}

CAR_EXPORT int car_ready(void) { return g.inited && !g.poisoned; }

static int car_enqueue_raw(const void* src, void* dst, size_t bytes, hipStream_t st, int slot) {
    if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;
    car_acquire<<<1, 32, 0, st>>>(g.flags_dev, g.counter, g.rank, CAR_SLOTS);
    for (int d2 = 0; d2 < g.world; ++d2) {
        char* dp = g.base[d2] + ((size_t)slot * g.world + g.rank) * bytes;
        if (hipMemcpyAsync(dp, g.staging, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -23;
    }
    car_reduce<<<8, 256, 0, st>>>((char* const*)g.d_inbox, g.flags_dev, g.counter,
                                  g.ws + g.out_off, (int)bytes, g.rank, CAR_SLOTS, slot);
    if (hipMemcpyAsync(dst, g.ws + g.out_off, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -24;
    return 0;
}

CAR_EXPORT int car_all_reduce(const void* src, void* dst, size_t bytes, void* stream) {
    if (!g.inited) return -20;
    if (g.poisoned) return -44;
    if (bytes > g.max_bytes) return -21;
    if (bytes % 16) return -25;
    hipStream_t st = (hipStream_t)stream;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &cs) != hipSuccess) return -26;

    // The poison check is a SYNCHRONOUS D2H copy. Doing it while a stream is capturing invalidates the
    // capture (hipErrorStreamCaptureInvalidated) - which is exactly what killed captures above ~26
    // collectives. It is a host-side diagnostic, so it only belongs on the eager path.
    if (cs == hipStreamCaptureStatusNone && (g.calls++ & 31u) == 0) {
        int pz = car_poison_check();
        if (pz != 0) return pz;
    }

    if (cs != hipStreamCaptureStatusNone) {
        // CAPTURE: no synchronising call, no graph launch. The SLOT still has to rotate or every layer of the
        // captured graph reuses one slot and serialises - Python advances the ring during tracing.
        // CAR_CAP_MODE bisects which op invalidates the capture.
        const char* m = getenv("CAR_CAP_MODE");
        int mode = m ? atoi(m) : 0;

        // OPTION B (default): inject the proven-correct eager plan as a CHILD GRAPH NODE into the graph
        // that torch is currently capturing, instead of issuing peer hipMemcpyAsync calls that ROCm does
        // not replay. The child must be wired into the capture's dependency chain: add it with the
        // capture's CURRENT tail dependencies, then make it the new tail via
        // hipStreamUpdateCaptureDependencies. Adding it with a null dependency list would make it a graph
        // ROOT and it could run before the staging copy that feeds it.
        if (mode == 7) {
            const int slot7 = (g.next_slot++) % CAR_SLOTS;
            // keep the staging hop: g.staging is a plain hipMalloc allocation with peer access, whereas the
            // caller's tensor may come from a pool the peer path cannot reach cheaply (measured 65 -> 46 t/s
            // when copying straight from src).
            if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;
            hipGraph_t cg = NULL; hipStreamCaptureStatus csx = hipStreamCaptureStatusNone;
            unsigned long long cid = 0; const hipGraphNode_t* deps7 = NULL; size_t nd7 = 0;
            if (hipStreamGetCaptureInfo_v2(st, &csx, &cid, &cg, &deps7, &nd7) != hipSuccess) return -26;
            if (!cg) return -27;
            hipGraphNode_t last7 = NULL;
            int rc7 = car_add_collective(cg, deps7, nd7, bytes, slot7, NULL, NULL, &last7);
            if (rc7 != 0) return rc7;
            if (hipStreamUpdateCaptureDependencies(st, &last7, 1, 0) != hipSuccess) return -33;
            // keep the output hop too: having the reduce kernel write straight into the caller's tensor
            // measured 65 -> 45 t/s, so the private out_off buffer plus a copy is faster in practice.
            if (hipMemcpyAsync(dst, g.ws + g.out_off, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess)
                return -24;
            return 0;
        }
        if (mode == 0 || mode == 6) {
            const int slot6 = (g.next_slot++) % CAR_SLOTS;
            car_plan_t* pl6 = car_get_plan(bytes, slot6);
            if (!pl6) return -30;
            if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;

            hipGraph_t capgraph = NULL;
            hipStreamCaptureStatus capstatus = hipStreamCaptureStatusNone;
            unsigned long long capid = 0;
            const hipGraphNode_t* deps = NULL;
            size_t ndeps = 0;
            if (hipStreamGetCaptureInfo_v2(st, &capstatus, &capid, &capgraph, &deps, &ndeps) != hipSuccess)
                return -26;
            if (capgraph == NULL) return -27;

            hipGraphNode_t child = NULL;
            if (hipGraphAddChildGraphNode(&child, capgraph, deps, ndeps, pl6->graph) != hipSuccess)
                return -31;
            if (hipStreamUpdateCaptureDependencies(st, &child, 1, 0) != hipSuccess)
                return -33;
            if (hipMemcpyAsync(dst, g.ws + g.out_off, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess)
                return -24;
            return 0;
        }
        // Rotate the ring HERE. A plain host counter increment is capture-safe (no sync, no driver call),
        // and every traced collective bakes its own slot into the graph. Without this all captured
        // collectives share one slot, serialise against each other, and the acquire gate deadlocks.
        const int slot = (g.next_slot++) % CAR_SLOTS;
        if (mode == 5) {                     // control: same launch count, NO host-mapped pointer
            car_noop<<<1, 32, 0, st>>>((int*)g.staging);
            return 0;
        }
        car_acquire<<<1, 32, 0, st>>>(g.flags_dev, g.counter, g.rank, CAR_SLOTS);
        if (mode == 1) return 0;
        if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;
        if (mode == 2) return 0;
        for (int d2 = 0; d2 < g.world; ++d2) {
            char* dp = g.base[d2] + ((size_t)slot * g.world + g.rank) * bytes;
            if (hipMemcpyAsync(dp, g.staging, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -23;
        }
        if (mode == 3) return 0;
        car_reduce<<<8, 256, 0, st>>>((char* const*)g.d_inbox, g.flags_dev, g.counter,
                                      g.ws + g.out_off, (int)bytes, g.rank, CAR_SLOTS, slot);
        if (hipMemcpyAsync(dst, g.ws + g.out_off, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -24;
        return 0;
    }

    const int slot = g.next_slot % CAR_SLOTS;
    car_plan_t* pl = car_get_plan(bytes, slot);
    if (!pl) {
        if (!g.plan_warned) {
            g.plan_warned = 1;
            fprintf(stderr, "car r%d: plan table full (%d plans) at bytes=%zu slot=%d\n",
                    g.rank, g.nplans, bytes, slot);
        }
        return -30;
    }
    if (hipMemcpyAsync(g.staging, src, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -22;
    if (hipGraphLaunch(pl->exec, st) != hipSuccess) return -23;
    if (hipMemcpyAsync(dst, g.ws + g.out_off, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return -24;
    g.next_slot++;
    return 0;
}

// capture helper: advance the ring from Python during graph tracing
CAR_EXPORT void car_advance_slot(void) { g.next_slot++; }
CAR_EXPORT void car_reset_slot(void) { g.next_slot = 0; }

CAR_EXPORT void car_shutdown(void) {
    for (int i = 0; i < g.nplans; ++i) {
        if (g.plans[i].exec) hipGraphExecDestroy(g.plans[i].exec);
        if (g.plans[i].graph) hipGraphDestroy(g.plans[i].graph);
    }
    g.nplans = 0;
    if (g.s) { hipStreamDestroy(g.s); g.s = nullptr; }
    g.inited = 0;
}
