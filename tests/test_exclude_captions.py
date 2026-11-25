import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanodit.data import EXCLUDED

ROOT = Path(__file__).resolve().parents[1]

CLEAN = {
    "plain": "A red fox in fresh snow at dawn, soft light... a quiet forest behind it.",
    "eleven_repeats": "ha" * 11 + " the joke lands",
    "quoted_latin": 'A storefront sign that reads "OPEN 24/7", photographed at night.',
    "word_user": "A user interface on a laptop screen, the assistant icon in the corner.",
}
DEFECTIVE = {
    "twelve_repeats": "ha" * 12,
    "one_character_run": "a vase" + "!" * 12,
    "japanese": "A poster with the words 東京 in large type.",
    "korean": "A sign reading 안녕하세요.",
    "escaped_bytes": "A caf\\xc3\\xa9 terrace in Paris.",
    "chat_turn": "user\nDescribe the image.",
    "chat_token": "<|im_start|>A dog on a beach.",
    "gemma_turn": "<start_of_turn>A cat.",
    "empty": "   ",
}


def test_the_exclusion_list_holds_exactly_the_rows_with_a_caption_defect(tmp_path):
    spec = importlib.util.spec_from_file_location("exclude_captions", ROOT / "scripts" / "exclude_captions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = CLEAN | DEFECTIVE
    table = pa.table(dict(key=list(rows), source=["t2i"] * len(rows), caption=list(rows.values())))
    pq.write_table(table, tmp_path / "bucket.parquet", row_group_size=4)
    module.main(str(tmp_path), str(tmp_path / "report.json"))
    assert (tmp_path / EXCLUDED).read_text().split() == sorted(DEFECTIVE)
