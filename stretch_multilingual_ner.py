import pandas as pd
import spacy
from transformers import pipeline
from collections import Counter
import random

def map_label(label):
    # Option B: apply a label mapping to a unified schema
    # xx_ent_wiki_sm: PER, LOC, ORG, MISC
    # xlm-roberta-base-wikiann-ner: PER, LOC, ORG
    # We map to: PERSON, GPE, ORG, MISC
    mapping = {
        'PER': 'PERSON',
        'LOC': 'GPE', # mapping LOC to GPE as per instructions
        'ORG': 'ORG',
        'MISC': 'MISC'
    }
    return mapping.get(label, label)

def get_entities_spacy(texts, model):
    all_entities = []
    texts_with_no_entities = 0
    for text in texts:
        doc = model(text)
        entities = [(ent.text, map_label(ent.label_)) for ent in doc.ents]
        if not entities:
            texts_with_no_entities += 1
        all_entities.extend(entities)
    return all_entities, texts_with_no_entities

def get_entities_hf(texts, model_pipeline):
    all_entities = []
    texts_with_no_entities = 0
    for text in texts:
        ents = model_pipeline(text)
        # ents is a list of dicts: [{'entity_group': 'PER', 'score': 0.9, 'word': 'Ali', ...}]
        entities = [(ent['word'], map_label(ent['entity_group'])) for ent in ents]
        if not entities:
            texts_with_no_entities += 1
        all_entities.extend(entities)
    return all_entities, texts_with_no_entities

def evaluate(language, texts, model_name, all_entities, empty_texts_count):
    total_words = sum(len(t.split()) for t in texts)
    total_ents = len(all_entities)
    density = (total_ents / total_words) * 100 if total_words > 0 else 0
    
    label_counts = Counter([label for text, label in all_entities])
    
    unique_entities = list(set(all_entities))
    examples = random.sample(unique_entities, min(3, len(unique_entities)))
    
    print(f"--- {language} | {model_name} ---")
    print(f"Total entities found: {total_ents}")
    print(f"Entities per 100 words (Density): {density:.2f}")
    print(f"Texts with no entities: {empty_texts_count}/{len(texts)}")
    print(f"Counts per type: {dict(label_counts)}")
    print(f"Examples: {examples}\n")
    
    return {
        'Language': language,
        'Model': model_name,
        'Total Entities': total_ents,
        'Density (per 100 words)': f"{density:.2f}",
        'Empty Texts': f"{empty_texts_count}/{len(texts)}",
        'Type Counts': dict(label_counts),
        'Examples': examples
    }

def main():
    print("Loading data...")
    df = pd.read_csv("data/climate_articles.csv")
    
    en_texts = df[df['language'] == 'en']['text'].tolist()[:20]
    ar_texts = df[df['language'] == 'ar']['text'].tolist()[:20]
    
    print(f"Selected {len(en_texts)} English and {len(ar_texts)} Arabic texts.")
    
    print("Loading models...")
    nlp_spacy = spacy.load("xx_ent_wiki_sm")
    # Using aggregation_strategy="simple" to group B-/I- tokens
    ner_hf = pipeline("ner", model="Davlan/xlm-roberta-base-wikiann-ner", aggregation_strategy="simple")
    
    results = []
    
    print("Processing English - spaCy...")
    ents, empty = get_entities_spacy(en_texts, nlp_spacy)
    results.append(evaluate("English", en_texts, "spaCy (xx_ent_wiki_sm)", ents, empty))
    
    print("Processing Arabic - spaCy...")
    ents, empty = get_entities_spacy(ar_texts, nlp_spacy)
    results.append(evaluate("Arabic", ar_texts, "spaCy (xx_ent_wiki_sm)", ents, empty))
    
    print("Processing English - HF...")
    ents, empty = get_entities_hf(en_texts, ner_hf)
    results.append(evaluate("English", en_texts, "HF (xlm-roberta-base-wikiann-ner)", ents, empty))
    
    print("Processing Arabic - HF...")
    ents, empty = get_entities_hf(ar_texts, ner_hf)
    results.append(evaluate("Arabic", ar_texts, "HF (xlm-roberta-base-wikiann-ner)", ents, empty))
    
    print("Done. Please refer to output for table generation.")

if __name__ == "__main__":
    main()
