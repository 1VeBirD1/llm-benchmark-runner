export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
vllm serve --model=xxx \
           --trust-remote-code \
           --max-cudagraph-capture-size 256 \
           --tensor-parallel-size 8 \
           --no-enable-prefix-caching