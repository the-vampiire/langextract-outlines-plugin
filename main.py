import textwrap

import langextract as lx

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


# Process Romeo & Juliet directly from Project Gutenberg
print("Downloading and processing Romeo and Juliet from Project Gutenberg...")

result = lx.extract(
    # text_or_documents="https://www.gutenberg.org/files/1513/1513-0.txt",
    text_or_documents="Lady Juliet gazed longingly at the stars, her heart aching for Romeo",
    prompt_description=prompt,
    examples=examples,
    model_id="outlines(transformers):microsoft/Phi-3-medium-4k-instruct",
    extraction_passes=3,  # Multiple passes for improved recall
    max_workers=20,  # Parallel processing for speed
    max_char_buffer=1000,  # Smaller contexts for better accuracy
)

print(f"Extracted {len(result.extractions)} entities from {len(result.text):,} characters")

# Save and visualize the results
lx.io.save_annotated_documents(
    [result], output_name="romeo_juliet_extractions.jsonl", output_dir="."
)
