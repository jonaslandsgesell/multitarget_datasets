"""Run one dataset's download_and_build() in an isolated interpreter (used by mtd-regenerate and by load() for
recipe-only datasets).  Usage: python -I _driver.py <folder>/load.py [<out_dir>]"""
import runpy, sys
mod = runpy.run_path(sys.argv[1], run_name="mtd_loader")
mod["download_and_build"](*sys.argv[2:3])
