#!/usr/bin/env bash
# Packs the results (finished or partial) into spark_results.zip. The model files are not included.
cd "$(dirname "$0")"
rm -f spark_results.zip
if command -v zip >/dev/null; then (cd spark_out && zip -qr ../spark_results.zip review_runs logs -x '*/items.jsonl')
else python3 -c "
import os,zipfile
z=zipfile.ZipFile('spark_results.zip','w',zipfile.ZIP_DEFLATED)
for top in ('review_runs','logs'):
    for d,_,fs in os.walk(os.path.join('spark_out',top)):
        for f in fs:
            if f!='items.jsonl': p=os.path.join(d,f); z.write(p,os.path.relpath(p,'spark_out'))
z.close()"; fi
echo "Wrote $(pwd)/spark_results.zip ($(du -h spark_results.zip | cut -f1))"
