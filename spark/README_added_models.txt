EXTRA RUNS ON THE DGX SPARK, PART 2: THE FOUR ADDED MODELS
==========================================================

What this does
  The four added models (Llama-3.2-3B, Llama-3.1-8B, Gemma-3-12B and
  Qwen3-30B-A3B) each have three stored runs, but only the first has the two
  further repeats that the comparison of transformations against repeats
  needs. This package adds those two repeats to runs 2 and 3 of each model:
  eight jobs, two answers per task. It works exactly like the first package.

What you need
  - About 130 GB of free disk space (the four models are about 110 GB).
    If the first package's folder is still there, you can delete it first:
        cd cascade-spark-runs && ./stop.sh; cd .. && sudo rm -rf cascade-spark-runs
  - A Hugging Face token whose account has access to the gated models:
        https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
        https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
        https://huggingface.co/google/gemma-3-12b-it
    and to the GPQA benchmark, as before. The token used for the earlier
    runs of these models already has all of this.

Steps (type these in a terminal on the Spark)
  1. Copy cascade-spark-runs-2.zip to the Spark and unpack it:
         unzip cascade-spark-runs-2.zip
         cd cascade-spark-runs-2
  2. Save your Hugging Face token in a file (replace hf_xxx with the token):
         echo "hf_xxx" > hf_token.txt
  3. Start:
         ./start.sh
     You can close the terminal. The runs continue in the background.
  4. Check progress whenever you like:
         ./status.sh

Using several Sparks
  Do steps 1 and 2 on each machine, then start a different part on each:
         ONLY=llama ./start.sh        (machine 1: both Llama models)
         ONLY=gemma ./start.sh        (machine 2: Gemma-3-12B)
         ONLY=qwen30b ./start.sh      (machine 3: Qwen3-30B-A3B)
  On each machine, "ALL DONE" then refers to that machine's part. Send back
  the spark_results.zip of each machine (rename them so that they do not
  overwrite each other, for example spark_results_llama.zip).

If something stops
  - Power cut, reboot, or a "STOP" message: run the same start command
    again. Finished tasks are kept and it continues where it stopped.
  - "vLLM did not start" right after a model download: the token probably
    lacks access to that model (see above). The reason is in
    spark_out/logs/vllm_failed.log.
  - The machine becomes very slow or runs out of memory: run ./stop.sh, then
        GPU_FRACTION=0.45 WORKERS=32 ./start.sh
    For Qwen3-30B-A3B keep GPU_FRACTION at 0.60 or higher: the model alone
    needs about 61 GB.
  - To pause on purpose: ./stop.sh    To continue: ./start.sh

How long it takes
  Rough guesses, based on the speed of the first package (a job of this
  kind took about five hours for Qwen3-8B):
    Llama-3.2-3B, two jobs       under 1 hour each
    Llama-3.1-8B, two jobs       about 1 hour each
    Gemma-3-12B, two jobs        1 to 2 hours each
    Qwen3-30B-A3B, two jobs      4 to 10 hours each (it reasons before answering)
  On one machine that is about a day; on three machines, overnight.
  If time is short, the first six jobs alone are useful.

How to tell that it finished
  ./status.sh prints "ALL DONE" at the top, and every run of that machine's
  part shows 1288 of 1288.

What to send back
  cascade-spark-runs-2/spark_results.zip (one per machine). It is written
  automatically at the end. For partial results, run ./make_zip.sh at any
  time. It contains only the models' answers and the logs (a few MB), not
  the models and not your token.

Afterwards, to free the disk space
  ./stop.sh
  cd .. && sudo rm -rf cascade-spark-runs-2
  docker rmi vllm/vllm-openai:v0.34.0 dh-client
