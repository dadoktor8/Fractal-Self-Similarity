from modelscope.msdatasets import MsDataset

# Try to get dataset info
ds = MsDataset.load('aemilia/AIGCDetectionBenchMark', split='train', streaming=False)  # Non-streaming to get length
print(f"Training set size: {len(ds)}")

# Check if there are other splits
try:
    test_ds = MsDataset.load('aemilia/AIGCDetectionBenchMark', split='test', streaming=False)
    print(f"Test set size: {len(test_ds)}")
except:
    print("No test split found")

try:
    val_ds = MsDataset.load('aemilia/AIGCDetectionBenchMark', split='validation', streaming=False)
    print(f"Validation set size: {len(val_ds)}")
except:
    print("No validation split found")