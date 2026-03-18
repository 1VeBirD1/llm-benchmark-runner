set -x
LOG_FILE="benchmark_$(date +%Y%m%d_%H%M%S).log"
CONCURRENCIES=("1" "2" "4" "8" "16" "32" "50" "64" "100" "128" "256")
NUM_PROMPTS=("2" "4" "8" "16" "32" "64" "100" "128" "200" "256" "512")
for ((i=0; i<${#CONCURRENCIES[@]}; i++)); do
        date | tee -a "$LOG_FILE"
        echo 'start benchmark' | tee -a "$LOG_FILE"
        PROMPT=${NUM_PROMPTS[$i]}
        CONCURRENCY=${CONCURRENCIES[$i]}
        vllm bench serve --backend vllm \
                         --model xxx \
                         --dataset-name sharegpt \
                         --dataset-path xxx \
                         --num-prompts $PROMPT \
                         --max-concurrency $CONCURRENCY \
                         --input-len 2048 \
                         --output-len 200 \
                         --port 8000 2>&1 | tee -a "$LOG_FILE"
        date | tee -a "$LOG_FILE"
done
echo "Log saved to: $LOG_FILE"