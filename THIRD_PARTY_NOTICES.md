# Third Party Notices

This project adapts small data-loading, dataset-download, and BPB utility ideas
from `openai/parameter-golf`, which is distributed under the MIT License.

Original project:
https://github.com/openai/parameter-golf

The adapted pieces are limited to:

- cached FineWeb downloader conventions
- uint16 token shard format checks
- deterministic contiguous token batching
- SentencePiece byte-count lookup tables for BPB-style metrics
