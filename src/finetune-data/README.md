# finetune-data

Builds the fine-tuning dataset from BD-Food33, CNFOOD-241 and the Chinese Food Caption photos:
decodes, deduplicates, splits into train, validation and test, and writes WebDataset shards.

Run: `make finetune-data`
Test: `cd src/finetune-data && uv run pytest --cov`
