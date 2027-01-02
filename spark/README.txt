EXTRA RUNS ON THE DGX SPARK
===========================

What this does
  It repeats the comparison of transformations against repeats so that every
  temperature setting has more than one run. It runs two small models locally
  (Phi-4 and Qwen3-8B) with vLLM in Docker. Nothing is sent to a hosted model,
  and it costs nothing besides electricity.

What you need
  - The DGX Spark with its normal system (Docker is already installed).
  - Internet access on the Spark, and about 80 GB of free disk space.
  - A Hugging Face token (the same one used for the earlier runs works).
    One of the benchmarks (GPQA) is gated, so the token's account must have
    accepted its terms at https://huggingface.co/datasets/Idavidrein/gpqa
    (already done if you use the earlier token).

Steps (type these in a terminal on the Spark)
  1. Copy cascade-spark-runs.zip to the Spark and unpack it:
         unzip cascade-spark-runs.zip
         cd cascade-spark-runs
  2. Save your Hugging Face token in a file (replace hf_xxx with the token):
         echo "hf_xxx" > hf_token.txt
  3. Start:
         ./start.sh
     You can close the terminal. The runs continue in the background.
  4. Check progress whenever you like:
         ./status.sh

  The first start downloads two Docker images (about 12 GB), a database
  benchmark (about 1 GB) and the two models (about 45 GB together). Depending on
  your connection this takes 20 to 60 minutes before the first task finishes.

If something stops
  - Power cut, reboot, or a "STOP" message: run ./start.sh again. Finished
    tasks are kept and it continues where it stopped.
  - "docker does not answer": run   sudo usermod -aG docker $USER
    then log out, log in again, and run ./start.sh.
  - The machine becomes very slow or runs out of memory: run ./stop.sh, then
        GPU_FRACTION=0.45 WORKERS=32 ./start.sh
  - To pause on purpose: ./stop.sh    To continue: ./start.sh

How long it takes
  I could not measure the speed of a DGX Spark, so these are rough guesses.
  There are six stages, in order of importance (see spark/jobs.txt):
    Stage 1  Phi-4, repeats for two existing runs      1 to 3 hours
    Stage 2  Phi-4 at temperatures 0.3 and 0.6         4 to 10 hours
    Stage 3  Qwen3-8B, repeats for two existing runs   10 to 24 hours
    Stage 4  Phi-4 at 0.3 and 0.6, third run           4 to 10 hours
    Stage 5  Qwen3-8B at temperature 1.0, second run   1 to 2 days
    Stage 6  Qwen3-8B at temperature 1.0, third run    1 to 2 days
  ./status.sh shows a line such as "400/1288 items, 3600s" for the run in
  progress, from which you can see the real speed. Stages 1 to 3 already answer
  most of the referee's question. You can stop after any stage and send what
  is there.

How to tell that it finished
  ./status.sh prints "ALL DONE" at the top, and every run shows 1288 of 1288.

What to send back
  One file:  cascade-spark-runs/spark_results.zip
  It is written automatically at the end. For partial results, run
      ./make_zip.sh
  at any time and send the same file. It contains only the models' answers and
  the logs (a few MB), not the models and not your token.

Afterwards, to free the disk space
  ./stop.sh
  cd .. && sudo rm -rf cascade-spark-runs
  docker rmi vllm/vllm-openai:v0.34.0 dh-client
