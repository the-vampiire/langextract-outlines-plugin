import os
import textwrap
from typing import Literal

import langextract as lx
import outlines
import torch
import transformers
from pydantic import BaseModel

from langextract_outlines.provider import OutlinesStructuredGenerationModel

# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#         - Avoid using `tokenizers` before the fork if possible
#         - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#         - Avoid using `tokenizers` before the fork if possible
#         - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#         - Avoid using `tokenizers` before the fork if possible
#         - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Define comprehensive prompt and examples for complex literary text
# prompt = textwrap.dedent("""\
#     Extract characters, emotions, and relationships from the given text.

#     Provide meaningful attributes for every entity to add context and depth.

#     Important: Use exact text from the input for extraction_text. Do not paraphrase.
#     Extract entities in order of appearance with no overlapping text spans.

#     Note: In play scripts, speaker names appear in ALL-CAPS followed by a period.""")

# examples = [
#     lx.data.ExampleData(
#         text=textwrap.dedent("""\
#             ROMEO. But soft! What light through yonder window breaks?
#             It is the east, and Juliet is the sun.
#             JULIET. O Romeo, Romeo! Wherefore art thou Romeo?"""),
#         extractions=[
#             lx.data.Extraction(
#                 extraction_class="character",
#                 extraction_text="ROMEO",
#                 attributes={"emotional_state": "wonder"},
#             ),
#             lx.data.Extraction(
#                 extraction_class="emotion",
#                 extraction_text="But soft!",
#                 attributes={"feeling": "gentle awe", "character": "Romeo"},
#             ),
#             lx.data.Extraction(
#                 extraction_class="relationship",
#                 extraction_text="Juliet is the sun",
#                 attributes={"type": "metaphor", "character_1": "Romeo", "character_2": "Juliet"},
#             ),
#             lx.data.Extraction(
#                 extraction_class="character",
#                 extraction_text="JULIET",
#                 attributes={"emotional_state": "yearning"},
#             ),
#             lx.data.Extraction(
#                 extraction_class="emotion",
#                 extraction_text="Wherefore art thou Romeo?",
#                 attributes={"feeling": "longing question", "character": "Juliet"},
#             ),
#         ],
#     )
# ]


# 1. Define the prompt and extraction rules
prompt = textwrap.dedent("""\
    Extract characters, emotions, and relationships in order of appearance.
    Use exact text for extractions. Do not paraphrase or overlap entities.
    Provide meaningful attributes for each entity to add context.""")

# 2. Provide a high-quality example to guide the model
examples = [
    lx.data.ExampleData(
        text="ROMEO. But soft! What light through yonder window breaks? It is the east, and Juliet is the sun.",
        extractions=[
            lx.data.Extraction(
                extraction_class="character",
                extraction_text="ROMEO",
                attributes={"emotional_state": "wonder"},
            ),
            lx.data.Extraction(
                extraction_class="emotion",
                extraction_text="But soft!",
                attributes={"feeling": "gentle awe"},
            ),
            lx.data.Extraction(
                extraction_class="relationship",
                extraction_text="Juliet is the sun",
                attributes={"type": "metaphor"},
            ),
        ],
    )
]


# ASK: not sure how to model this, tried several different approaches and none were functional
# switched to this absolutely basic one and its still failing


class SimpleExtraction(BaseModel):
    extraction_text: str
    extraction_class: Literal["character"] | Literal["emotion"] | Literal["relationship"]


# class ExtractionBase(BaseModel):
#     extraction_text: str
#     extraction_class: str


# class Character(ExtractionBase):
#     extraction_class: Literal["character"] = "character"
#     emotional_state: str


# class Emotion(ExtractionBase):
#     extraction_class: Literal["emotion"] = "emotion"
#     feeling: str


# class Relationship(ExtractionBase):
#     extraction_class: Literal["relationship"] = "relationship"
#     type: str

# class ExtractionSchema(BaseModel):
#     character: Character | None = None
#     emotion: Emotion | None = None
#     relationship: Relationship | None = None

# class ExtractionSchema(BaseModel):
#     extraction: Character | Emotion | Relationship = Field(discriminator="extraction_class")


# Process Romeo & Juliet directly from Project Gutenberg
# print("Downloading and processing Romeo and Juliet from Project Gutenberg...")

model_id = "microsoft/Phi-3-medium-4k-instruct"
tf_tokenizer = transformers.AutoTokenizer.from_pretrained(
    model_id,
    # padding_side="left",
    # trust_remote_code=True,
)
tf_model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="mps",
    # trust_remote_code=True,
    # pad_token_id=tf_tokenizer.eos_token_id
)

result = lx.extract(
    # text_or_documents="https://www.gutenberg.org/files/1513/1513-0.txt",
    text_or_documents="Lady Juliet gazed longingly at the stars, her heart aching for Romeo",
    prompt_description=prompt,
    examples=examples,
    max_workers=1,
    extraction_passes=3,
    # model_id="outlines",
    # extraction_passes=3,  # Multiple passes for improved recall
    # max_workers=20,  # Parallel processing for speed
    max_char_buffer=1000,  # Smaller contexts for better accuracy
    # TODO: use model param to encapsulate everything?
    model=OutlinesStructuredGenerationModel(
        model=outlines.from_transformers(tf_model, tf_tokenizer),
        output_type=SimpleExtraction,
    ),
)

print(f"Extracted {len(result.extractions)} entities from {len(result.text):,} characters")

# Save and visualize the results
lx.io.save_annotated_documents(
    [result], output_name="romeo_juliet_extractions.jsonl", output_dir="."
)
