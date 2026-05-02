# Multilingual NER Comparison

## Comparison Table

Label mapping applied (Option B):
- `PER` -> `PERSON`
- `LOC` -> `GPE`
- `ORG` -> `ORG`
- `MISC` -> `MISC`

| Language | Model | Total Entities | Density (per 100 words) | No Entities Found | Counts per Type | Examples |
|----------|-------|----------------|-------------------------|-------------------|-----------------|----------|
| English | spaCy (`xx_ent_wiki_sm`) | 58 | 4.75 | 0/20 | PERSON: 6, ORG: 15, MISC: 11, GPE: 26 | 'New York' (GPE), 'NASA' (ORG), 'UNFCCC' (ORG) |
| Arabic | spaCy (`xx_ent_wiki_sm`) | 20 | 2.15 | 5/20 | PERSON: 9, MISC: 7, ORG: 2, GPE: 2 | 'وقّع الأردن' (MISC), 'دول' (ORG), 'نُشرت' (MISC) |
| English | HF (`xlm-roberta-base`) | 93 | 7.62 | 0/20 | PERSON: 10, ORG: 55, GPE: 28 | 'Simon Stiell' (PERSON), 'World Meteorological Organization' (ORG) |
| Arabic | HF (`xlm-roberta-base`) | 64 | 6.88 | 0/20 | ORG: 33, GPE: 29, PERSON: 2 | 'دبي' (GPE), 'قانون الطاقة المتجددة' (ORG), 'القارة القطبية' (GPE) |

## Analysis

**Cross-Lingual Challenges in Arabic NER:**
Extracting entities from Arabic text presents unique challenges compared to English, primarily due to the lack of capitalization and the language's rich morphological complexity. In English, capital letters serve as strong orthographic signals for proper nouns, allowing even lightweight statistical models to perform reasonably well. In Arabic, proper nouns look identical to regular nouns, and prefixes or suffixes (like conjunctions "و" or prepositions "ب") attach directly to the word stem, obscuring entity boundaries. This is highly evident in the spaCy `xx_ent_wiki_sm` results: it found only 20 total entities in Arabic (compared to 58 in English), failed to find any entities in 25% of the Arabic texts, and hallucinated entities by tagging regular verbs like "وقّع" (signed) or "نُشرت" (published) as MISC or PERSON. While the transformer-based Hugging Face model (`xlm-roberta-base-wikiann-ner`) performed significantly better by leveraging deep contextual embeddings to identify 64 entities (including 33 ORGs and 29 GPEs), it still extracted fewer entities overall than its English run, highlighting that Arabic NER remains inherently harder across different model architectures.

**Implications for Bilingual NLP in the MENA Region:**
For professional NLP applications in the MENA region, these cross-lingual disparities mean that relying on simple, out-of-the-box multilingual statistical models will lead to heavily skewed analytics. If a bilingual climate dashboard uses lightweight models, English documents will appear artificially richer in entities, while Arabic documents will suffer from severe underrepresentation and poor searchability. To build reliable systems in environments like Jordan, developers must prioritize robust, context-aware transformer models (like XLM-RoBERTa) that can handle Arabic morphology, while also applying strict label mapping to normalize outputs across languages. Furthermore, teams must design evaluation frameworks that actively monitor language-specific failure modes, ensuring that intelligence extracted from Arabic news and reports is treated with the same fidelity as English sources in dual-language pipelines.
