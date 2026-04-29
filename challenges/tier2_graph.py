import pandas as pd
import spacy
import matplotlib.pyplot as plt
import networkx as nx
from itertools import combinations
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from entity_analysis import load_corpus, preprocess_corpus

def run_entity_relationship_graph():
    nlp = spacy.load("en_core_web_sm")
    df = load_corpus("data/climate_articles.csv")
    df = preprocess_corpus(df)
    
    en_df = df[df['language'] == 'en']
    
    edges = []
    
    for _, row in en_df.iterrows():
        doc = nlp(str(row['text']))
        
        # Document-level co-occurrence
        doc_ents = sorted(list(set([ent.text for ent in doc.ents if ent.label_ in ['ORG', 'GPE', 'LOC', 'PERSON']])))
        for a, b in combinations(doc_ents, 2):
            edges.append({'entity_1': a, 'entity_2': b, 'relationship_level': 'document'})
            
        # Sentence-level co-occurrence
        for sent in doc.sents:
            sent_ents = sorted(list(set([ent.text for ent in sent.ents if ent.label_ in ['ORG', 'GPE', 'LOC', 'PERSON']])))
            for a, b in combinations(sent_ents, 2):
                edges.append({'entity_1': a, 'entity_2': b, 'relationship_level': 'sentence'})
                
    if not edges:
        print("No entities found for graph.")
        return
        
    edge_df = pd.DataFrame(edges)
    
    # Calculate weights: sentence-level = weight 2, document-level = weight 1
    # We first group by entity_1, entity_2, relationship_level to count
    counts = edge_df.groupby(['entity_1', 'entity_2', 'relationship_level']).size().reset_index(name='count')
    
    # Calculate a composite weight for visualization
    def calc_weight(row):
        return row['count'] * (2 if row['relationship_level'] == 'sentence' else 1)
        
    counts['weight'] = counts.apply(calc_weight, axis=1)
    
    # Export edge list
    counts.to_csv("entity_relationships.csv", index=False)
    print("Exported entity_relationships.csv")
    
    # Visualization - Top 30 relationships by composite weight
    top_edges = counts.groupby(['entity_1', 'entity_2'])['weight'].sum().reset_index()
    top_edges = top_edges.sort_values('weight', ascending=False).head(30)
    
    G = nx.Graph()
    for _, row in top_edges.iterrows():
        G.add_edge(row['entity_1'], row['entity_2'], weight=row['weight'])
        
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.5, seed=42)
    
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    max_weight = max(weights) if weights else 1
    normalized_weights = [5 * (w / max_weight) for w in weights]
    
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='lightblue', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=normalized_weights, alpha=0.5, edge_color='gray')
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
    
    plt.title('Top 30 Entity Relationships (Sentence vs Document Co-occurrence)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("entity_relationship_graph.png")
    plt.close()
    print("Saved entity_relationship_graph.png")

if __name__ == "__main__":
    run_entity_relationship_graph()
