#!/usr/bin/env bash
cd /srv/patch-stage/bench
M="MODEL=/models/Qwen3.5-4B-W4A8-gs128-newcorpus IMAGE=v31-dflash:1.3 TP=2 GPUS=2,3 SPEC_JSON=\"\" DFLASH_MOUNTS=\"\" SPEC_METRICS_ARGS=\"\" PREFIX=0 EXTRA_DOCKER_ARGS=--cpuset-cpus=0-17\\ --cpuset-mems=0\\ --cap-add=SYS_NICE"
eval "$M ./run_locked_w4a8.sh v1-prod decode" && eval "$M ./run_locked_w4a8.sh v1-prod pp"
echo "ALL_DONE rc=$?"
