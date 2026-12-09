set shell := ["bash", "-c"]

# check the setup (dependencies, config)
setup-check:
	python scripts/check_setup.py

# small test-mode scan to confirm everything works
scan-test:
	python run_optimized_scan.py --test-mode

# full market scan, conservative rate limits
scan:
	python run_optimized_scan.py --conservative

# strict Minervini screen (8/8 trend template + VCP), writes data/minervini/latest.json
minervini:
	python run_minervini_scan.py

# quick Minervini smoke run on 150 stocks
minervini-test:
	python run_minervini_scan.py --max-tickers 150 --out-dir /tmp/minervini-test

# local results dashboard on port 5050
dashboard:
	python dashboard.py
