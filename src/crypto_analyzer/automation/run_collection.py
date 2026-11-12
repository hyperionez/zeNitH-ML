import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
os.chdir(project_root)
sys.path.insert(0, project_root)
from crypto_analyzer.automation.collector import DataCollector

collector = DataCollector(data_folder='historical_data')
collector.collect_all_symbols()
