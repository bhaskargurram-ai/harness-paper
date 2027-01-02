"""Download the BIRD mini-dev databases (needed by the database-querying tasks) into $BIRD_DIR. Safe to rerun."""
import glob, os, shutil, urllib.request, zipfile

dst = os.environ["BIRD_DIR"]
if os.path.exists(f"{dst}/mini_dev_sqlite.json") and os.path.isdir(f"{dst}/dev_databases"):
    print("BIRD already present")
    raise SystemExit
tmp = os.path.dirname(dst.rstrip("/")) + "/bird_tmp"
os.makedirs(tmp, exist_ok=True)
print("downloading BIRD mini-dev (about 800 MB) ...", flush=True)
urllib.request.urlretrieve("https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip", f"{tmp}/minidev.zip")
zipfile.ZipFile(f"{tmp}/minidev.zip").extractall(tmp)
os.makedirs(dst, exist_ok=True)
shutil.copy(glob.glob(f"{tmp}/**/mini_dev_sqlite.json", recursive=True)[0], dst)
shutil.copytree(glob.glob(f"{tmp}/**/dev_databases", recursive=True)[0], f"{dst}/dev_databases", dirs_exist_ok=True)
shutil.rmtree(tmp, ignore_errors=True)
print("BIRD ready:", os.listdir(dst))
