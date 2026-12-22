---
layout: referia
title: "Extract (test fixture shaped like dods-pub-dialogue 02_extract.md)"
review:
  - type: Section
    entries:
      - type: PopulateButton
        field: _refresh_concern
        args:
          compute: &concern_compute
            function: llm_extract_phrases
            field: [concern_payload, concern_phrases]
            row_args:
              text: text
              chunk_id: unit_id
              doc_id: doc_id
              filename: filename
              technology: technology
              year: year
              prompt_template: concern_prompt_A_current
              model: extract_model
              min_words: extract_min_words
              max_words: extract_max_words
              sentinel_concern: extract_sentinel_concern
              tech_words: tech_words
              char_cap: extraction_text_char_cap
            args:
              kinds: [concern]
      - type: PopulateButton
        field: _refresh_benefit
        args:
          compute: &benefit_compute
            function: llm_extract_phrases
            row_args:
              text: text
              chunk_id: unit_id
              prompt_template: benefit_prompt_A_current
              model: extract_model
              min_words: extract_min_words
              max_words: extract_max_words
              sentinel_benefit: extract_sentinel_benefit
            args:
              kinds: [benefit]
  - type: PopulateButton
    field: _extract_concern
    args:
      compute: *concern_compute
---
Body text.
