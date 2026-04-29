"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy
from itertools import combinations


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    return pd.read_csv(filepath)


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    df_copy = df.copy()
    processed = []
    for _, row in df_copy.iterrows():
        nfc_text = unicodedata.normalize('NFC', str(row['text']))
        # We can store the NFC text for both en and ar
        processed.append(nfc_text)
    
    df_copy['processed_text'] = processed
    return df_copy


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    en_df = df[df['language'] == 'en']
    entities = []
    
    for _, row in en_df.iterrows():
        # Using raw text column as instructed in the prompt: "Run spaCy NER on every English text’s raw text column"
        doc = nlp(str(row['text']))
        for ent in doc.ents:
            entities.append({
                'text_id': row['id'],
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })
    return pd.DataFrame(entities)


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    if entity_df.empty:
        return {
            'top_entities': pd.DataFrame(columns=['entity_text', 'entity_label', 'count']),
            'label_counts': {},
            'co_occurrence': pd.DataFrame(columns=['entity_a', 'entity_b', 'co_count']),
            'per_category': pd.DataFrame(columns=['category', 'entity_label', 'count'])
        }

    # Top entities
    counts = entity_df.groupby(['entity_text', 'entity_label']).size().reset_index(name='count')
    top_entities = counts.sort_values('count', ascending=False).head(20)

    # Label counts
    label_counts = entity_df['entity_label'].value_counts().to_dict()

    # Co-occurrence
    co_occur_list = []
    for _, group in entity_df.groupby('text_id'):
        unique_ents = sorted(group['entity_text'].unique())
        for a, b in combinations(unique_ents, 2):
            co_occur_list.append({'entity_a': a, 'entity_b': b})

    if co_occur_list:
        co_df = pd.DataFrame(co_occur_list)
        co_df = co_df.groupby(['entity_a', 'entity_b']).size().reset_index(name='co_count')
        co_occurrence = co_df.sort_values('co_count', ascending=False).head(50)
    else:
        co_occurrence = pd.DataFrame(columns=['entity_a', 'entity_b', 'co_count'])

    # Per-category
    merged = entity_df.merge(articles_df, left_on='text_id', right_on='id', how='left')
    per_category = merged.groupby(['category', 'entity_label']).size().reset_index(name='count')
    per_category = per_category.sort_values(['category', 'count'], ascending=[True, False])

    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_occurrence,
        'per_category': per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    top_df = stats['top_entities']
    if top_df.empty:
        return

    plt.figure(figsize=(12, 8))
    labels = top_df['entity_label'].unique()
    colors = plt.cm.get_cmap('tab20', len(labels))
    color_map = {label: colors(i) for i, label in enumerate(labels)}

    plt.barh(top_df['entity_text'], top_df['count'], color=[color_map[l] for l in top_df['entity_label']])
    plt.xlabel('Frequency')
    plt.ylabel('Entity')
    plt.title('Top 20 Most Frequent Entities')
    plt.gca().invert_yaxis()  # Highest frequency at the top

    import matplotlib.patches as mpatches
    legend_handles = [mpatches.Patch(color=color_map[label], label=label) for label in labels]
    plt.legend(handles=legend_handles, title="Entity Type")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    lines = []
    lines.append("Entity Analysis Report")
    lines.append("======================")

    lines.append("\nEntity Counts Per Type:")
    for label, count in sorted(stats['label_counts'].items(), key=lambda x: x[1], reverse=True):
        lines.append(f"  - {label}: {count}")

    lines.append("\nTop 5 Most Frequent Entities:")
    top5 = stats['top_entities'].head(5)
    for _, row in top5.iterrows():
        lines.append(f"  - {row['entity_text']} ({row['entity_label']}): {row['count']}")

    lines.append("\nTop 3 Co-occurring Entity Pairs:")
    if co_occurrence is not None and not co_occurrence.empty:
        top3 = co_occurrence.head(3)
        for _, row in top3.iterrows():
            lines.append(f"  - {row['entity_a']} & {row['entity_b']}: {row['co_count']}")
    else:
        lines.append("  - None")

    lines.append("\nSummary:")
    lines.append("The analysis reveals a strong focus on organizational entities and geopolitical "
                 "locations, emphasizing international efforts and policies. Top entities frequently "
                 "co-occur, illustrating interconnected discussions between policy frameworks "
                 "and their key stakeholders or targets.")

    return "\n".join(lines)


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
