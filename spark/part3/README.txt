EXTRA RUNS ON THE DGX SPARK, PART 3: CLOSING THE PAPER'S LIMITATIONS
====================================================================

What this does
  Corrections (needed before submission):
    - Gemma-3-12B, database querying, three runs. The program that read the
      answers missed queries written in a code block, so nearly all of this
      model's queries counted as empty. The reader is fixed.
    - Qwen3-30B-A3B, one more full run, and database querying again for runs
      2 and 3. The stored run 1 came from a different version of this model.
  Limitations it can close:
    - 1,000 NEW tasks that nobody has looked at yet (names ending in _new).
      All rules are fixed now, so this is a clean confirmation.
    - Confidence scores and the other gates in runs 2 and 3 (_rev).
    - A second wording of the prompts (_prompt2).
    - 200 easier new scheduling tasks (_easy).

What you need
  - About 130 GB of free disk space. You can delete the earlier packages first:
        cd cascade-spark-runs-2 && ./stop.sh; cd .. && sudo rm -rf cascade-spark-runs-2
  - The same Hugging Face token as before.

Steps (on each Spark)
  1. Copy cascade-spark-runs-3.zip to the Spark and unpack it:
         unzip cascade-spark-runs-3.zip
         cd cascade-spark-runs-3
  2. Save your Hugging Face token (replace hf_xxx with the token):
         echo "hf_xxx" > hf_token.txt
  3. Start that machine's part:
         MACHINE=1 ./start.sh      (first Spark)
         MACHINE=2 ./start.sh      (second Spark)
         MACHINE=3 ./start.sh      (third Spark)
     With one Spark only, run ./start.sh and it does everything in order.
     You can close the terminal.
  4. Check progress:
         ./status.sh

If time is short
  Machines 1 and 2 matter most: they hold the corrections and the new tasks.
  Jobs run in order of importance, so partial results are useful too.

How long it takes (rough guesses from your earlier runs)
    machine 1     about 10 to 15 hours
    machine 2     about 1 to 2 days
    machine 3     about 2 to 3 days
  If your machines cope, WORKERS=320 GPU_FRACTION=0.80 in front of
  ./start.sh makes it faster, as in your last runs:
         MACHINE=2 WORKERS=320 GPU_FRACTION=0.80 ./start.sh

If something stops
  Run the same start command again. Finished tasks are kept.
  If the machine becomes very slow: ./stop.sh, then
         MACHINE=1 WORKERS=32 GPU_FRACTION=0.60 ./start.sh
  A line starting with "PROBLEM" means that one job is incomplete; the rest
  go on. Run the start command once more at the end to retry it.

Please do not change the jobs or the settings in spark/jobs.txt. If you have
to, write down what you changed and put the note in the zip.

What to send back
  spark_results.zip from each machine. It is written at the end, or at any
  time with ./make_zip.sh. Rename them (for example spark_results_m1.zip).
  They hold only the models' answers and logs, not the models or your token.
