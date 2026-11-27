"""Run one dataset's download_and_build() (called by mtd-regenerate in an isolated interpreter)."""
import runpy, sys
mod = runpy.run_path(sys.argv[1], run_name="mtd_loader")
mod["download_and_build"]()
