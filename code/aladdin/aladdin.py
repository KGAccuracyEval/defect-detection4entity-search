import os.path

import networkx as nx
import pandas as pd
import json
from node2vec import Node2Vec
import numpy as np
import argparse
import random
import torch
#import transformers
#from transformers import DistilBertTokenizer, DistilBertModel
from gensim.models import Word2Vec
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, f1_score, balanced_accuracy_score, confusion_matrix, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, MaxAbsScaler
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
import xgboost as xgb
scaler_0 = StandardScaler()
random_stat = 42
random.seed(random_stat)         # Python's built-in random
np.random.seed(random_stat)
path_root = '.'

def load_facts(save_triples=False):
    facts = []
    df = pd.read_csv(f'{path_root}/data/facts/fact_ranking_coll_strata.tsv', delimiter='\t')
    df['en_id'] = df['en_id'].map(
        lambda x: str(x).replace('<dbpedia:', 'http://dbpedia.org/resource/').replace('>', ''))
    # save triples for transE as kg.json
    if save_triples:
        triples = {str(row['id']): [row['en_id'], row['pred'], row['obj']] for i, row in df.iterrows()}
        json.dump(triples, open(f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json', 'w'))

    return df


def readRunFact(file):
    """
    read run and convert into dataframe
    :param file: input run
    :return: run as pandas dataframe
    """

    fformat = file.split('.')[-1]
    if fformat != 'run':
        print('Format allowed is: run')
        raise Exception

    if 'total' in file:
        df = pd.read_csv(file, sep='\t',
                         names=['query', 'entity', 'fact_id', 'rank', 'score', 'model', 'id', 'qid', 'qtext',
                                'subj', 'pred', 'obj', 'imp', 'rel', 'utility', 'quality', 'stratum',
                                'quality_total', 'rank_q'])
    else:
        df = pd.read_csv(file, sep='\t', names=['qid', 'entity', 'id', 'rank', 'score', 'model'])
    has_none = df.isnull().values.any()
    if has_none:
        df = pd.read_csv(file, sep=' ', names=['qid', 'entity', 'id', 'rank', 'score', 'model'])

    return df

def print_data(y_test,y_pred, y_pred_classes):
    # print(len([x for x in y_pred_classes if x == 1]))
    # print(len([x for x in y_test if x == 1]))
    # print(len([x for x in y_pred_classes if x == 0]))
    # print(len([x for x in y_test if x == 0]))
    print('CONFUSION MATRIX')
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_classes).ravel()
    # print('true negative', tn)
    # print('false positive', fp)
    # print('false negatives', fn)
    # print('true positives', tp)
    rapp = tp / (tp + fn)
    rappn = tn / (fp + tn)
    # print('predicted positives', rapp)
    # print('predicted negatives', rappn)
    print(confusion_matrix(y_test, y_pred_classes))


    f1 = f1_score(y_test, y_pred_classes)
    print('f1', f1)
    f1_micro = f1_score(y_test, y_pred_classes, average='micro')
    print('micro', f1_micro)
    f1_macro = f1_score(y_test, y_pred_classes, average='macro')
    print('macro', f1_macro)
    f1_weighted = f1_score(y_test, y_pred_classes, average='weighted')
    print('weighted', f1_weighted)

    # Calcola l'RMSE per questo fold
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred_classes)
    accuracy = accuracy_score(y_test, y_pred_classes)
    print('rmse', rmse)
    print('balanced accuracy', balanced_accuracy)
    print('accuracy', accuracy)
    return f1, f1_micro, f1_macro, f1_weighted, rmse, balanced_accuracy

def createNXGraph():
    # Carica il file delle triple (soggetto, predicato, oggetto)
    with open(f'{path_root}/data/DBPEDIA/data/kg.json', 'r') as f:
        triples = json.load(f)

    # Crea un DataFrame per gestire meglio i dati
    data = pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in triples.items()], columns=['id', 'subject', 'predicate', 'object'])

    # Crea un grafo non orientato
    G = nx.Graph()

    # Aggiungi gli archi per ogni tripla (soggetto -> predicato -> oggetto)
    for _, row in data.iterrows():
        G.add_edge(row['subject'], row['object'], label=row['predicate'])


    with open(f'{path_root}/data/DBPEDIA/data/gt.json', 'r') as f:
        labels_data = json.load(f)

    for node in G.nodes():
        if node is None or (isinstance(node, float) and math.isnan(node)):
            print(f"❌ Nodo non valido: {node}")
    G.remove_nodes_from([n for n in G.nodes() if n is None or (isinstance(n, float) and math.isnan(n))])

    return G,triples,labels_data



from pykeen.triples import TriplesFactory
from pykeen.pipeline import pipeline
from pykeen.nn.representation import Embedding  # noqa: E402

def transE(kg_path =None,embeddings_path=None,labels=True):
    if os.path.exists(embeddings_path):
        with open(f'{path_root}/data/DBPEDIA/data/gt.json', 'r') as f:
            labels_data = json.load(f)
        f.close()
        with open(embeddings_path, 'rb') as f:
            concatenated_embeddings = pickle.load(f)

            # embedding_df = pd.DataFrame(concatenated_embeddings)
            # for i,row in embedding_df.iterrows():
            #     print(row['triple_embedding'])

        f.close()
        return concatenated_embeddings, labels_data

    with open(kg_path, 'r') as f:
        triples = json.load(f)

    # Crea un DataFrame per gestire meglio i dati
    df = pd.DataFrame([(v[0], v[1], str(v[2])) for k, v in triples.items()], columns=['subject', 'predicate', 'object'])

    # Assuming your dataframe has columns 'subject', 'predicate', 'object'
    triples_factory = TriplesFactory.from_labeled_triples(
        triples=df[['subject', 'predicate', 'object']].values,
    )

    training = triples_factory
    validation = triples_factory
    testing = triples_factory

    d = training
    # Display the first few triples
    triples_factory.triples
    result = pipeline(
        model='TransE',
        loss="FocalLoss", #softplus
        training=training,
        testing=testing,
        validation=validation,
        random_seed=random_stat,
        model_kwargs=dict(embedding_dim=384),
        optimizer_kwargs=dict(lr=0.1),
        training_kwargs=dict(num_epochs=100, use_tqdm_batch=False),
    )


    model = result.model
    entity_representation_modules = model.entity_representations
    relation_representation_modules = model.relation_representations
    entity_embeddings = entity_representation_modules[0]
    relation_embeddings = relation_representation_modules[0]
    assert isinstance(entity_embeddings, Embedding)
    assert isinstance(relation_embeddings, Embedding)
    entity_embedding_tensor = entity_embeddings()
    relation_embedding_tensor = relation_embeddings()

    # Crea dizionari per mappare gli ID alle entità e relazioni
    entity_to_id = triples_factory.entity_to_id
    relation_to_id = triples_factory.relation_to_id

    concatenated_embeddings = []
    with open(kg_path, 'r') as f:
        triples = json.load(f)

    # Crea un DataFrame per gestire meglio i dati
    df = pd.DataFrame([(k, v[0], v[1], str(v[2])) for k, v in triples.items()], columns=['id','subject', 'predicate', 'object'])

    for _, row in df.iterrows():
        idtriple, s, p, o = row['id'], row['subject'], row['predicate'], row['object']
        print(s,p,o)
        s_id = entity_to_id[s]
        p_id = relation_to_id[p]
        o_id = entity_to_id[o]
        print(s_id)
        print(p_id)
        print(o_id)

        s_emb = entity_embedding_tensor[s_id]
        p_emb = relation_embedding_tensor[p_id]
        o_emb = entity_embedding_tensor[o_id]
        # Concatena gli embedding in un singolo vettore (lunghezza: 128*3 = 384)
        concat_emb = torch.cat([s_emb, p_emb, o_emb]).detach().cpu().numpy()
        print(concat_emb)
        concatenated_embeddings.append({
            'id':idtriple,
            'subject': s,
            'predicate': p,
            'object': o,
            'triple_embedding': concat_emb
        })

        #json.dump(concatenated_embeddings,open(f'{path_root}/data/DBPEDIA/data/kg_embeddings.json','w'))
    if labels:
        with open(f'{path_root}/data/DBPEDIA/data/gt.json', 'r') as f:
            labels_data = json.load(f)
        f.close()
    else:
        labels_data = None
    with open(embeddings_path, 'wb') as f:
        pickle.dump(concatenated_embeddings, f)
    f.close()
    return concatenated_embeddings, labels_data

def node2vec(G,triples_data):
    # Crea un oggetto Node2Vec
    node2vec = Node2Vec(G, dimensions=128, walk_length=5, num_walks=10, workers=4)
    model = node2vec.fit(
        window=5,
        min_count=1,
        batch_words=128,
        sg=1,
        workers=4
    )
    print('done')
    # Ottieni gli embeddings per tutti i nodi (entità)
    subject_embeddings = {subject: model.wv[subject] for subject, _, _ in triples_data.values()}
    #predicate_embeddings = {predicate: model.wv[predicate] for _, predicate, _ in triples_data.values()}
    object_embeddings = {}

    for triple in triples_data.values():
        _, _, obj = triple
        if obj is not None and not (isinstance(obj, float) and math.isnan(obj)):
            object_embeddings[obj] = model.wv[obj]
        else:
            object_embeddings[obj] = np.zeros(model.vector_size)
    return subject_embeddings, object_embeddings


def createDatasetTransE(concatenated_embeddings, labels_data):
    X = []
    y = []

    # Crea il dataset X (caratteristiche) e y (target)
    for emb in concatenated_embeddings:
        idx = emb['id']
        features = emb['triple_embedding']
        X.append(features)
        if labels_data is not None:
            y.append(labels_data.get(str(idx), 0))  # Etichetta corretta/errata

    X = np.array(X)
    y = np.array(y)
    return X, y

def splitData(X,y,online=False,test=False,red = 6000): # inizialmente red=5000
    def undersample_class_1(X, y, n_remove=5000, seed=None):
        rng = np.random.default_rng(seed)

        # Trova tutti gli indici con y == 1
        idx_1 = np.where(y == 1)[0]

        if len(idx_1) < n_remove:
            raise ValueError("Non ci sono abbastanza elementi con etichetta 1 da rimuovere.")

        # Scegli randomicamente 3000 indici da rimuovere
        idx_to_remove = rng.choice(idx_1, n_remove, replace=False)

        # Costruisci i nuovi array rimuovendo quegli indici
        mask = np.ones(len(y), dtype=bool)
        mask[idx_to_remove] = False

        return X[mask], y[mask]
    # keep 1000 annotated data for testing balanced 2/3 1 and 1/3 0
    def get_balanced_subset(X, y, n_1=666, n_0=333, seed=None):
        rng = np.random.default_rng(seed)

        # Find indices for each label
        idx_1 = np.where(y == 1)[0]
        idx_0 = np.where(y == 0)[0]

        if len(idx_1) < n_1 or len(idx_0) < n_0:
            raise ValueError("Not enough samples in one of the classes.")

        # Sample without replacement
        sample_idx_1 = rng.choice(idx_1, n_1, replace=False)
        sample_idx_0 = rng.choice(idx_0, n_0, replace=False)

        # Combine and shuffle
        final_idx = np.concatenate([sample_idx_1, sample_idx_0])
        rng.shuffle(final_idx)
        total_idx = np.arange(len(y))
        remaining_idx = np.setdiff1d(total_idx, final_idx)
        return X[final_idx], y[final_idx], X[remaining_idx], y[remaining_idx]

    # Example usage:
    X_online,y_online = None,None
    X_test,y_test = None, None
    if online:
        X_online, y_online, X, y = get_balanced_subset(X, y, n_1=700, n_0=300, seed=random_stat)
    # split in training and test
    if test:
        X_test, y_test, X, y = get_balanced_subset(X, y, n_1=700, n_0=300, seed=random_stat)
    # undersampling

    X_reduced, y_reduced = undersample_class_1(X, y, n_remove=red, seed=random_stat) # con online è 5000
    print(len([x for x in y_reduced if x == 1]))
    print(len([x for x in y_reduced if x == 0]))
    return X_online, y_online, X_reduced, y_reduced, X_test, y_test



def createDataset(subject_embeddings, object_embeddings,triples_data,labels_data):
    X = []
    y = []

    # Crea il dataset X (caratteristiche) e y (target)
    for idx, (subject, predicate, obj) in triples_data.items():
        features = np.concatenate([subject_embeddings[subject], object_embeddings[obj]])
        X.append(features)
        y.append(labels_data.get(str(idx), 0))  # Etichetta corretta/errata

    X = np.array(X)
    y = np.array(y)
    return X, y





from sklearn.linear_model import SGDClassifier, SGDRegressor

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.metrics import mean_squared_error
import math
def trainModelKFold(X, y):
    # Definisci il modello RandomForest
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Inizializza StratifiedKFold per la Cross Validation (anche se per regressione la stratificazione non è strettamente necessaria, usiamo qui per motivi di uniformità nella distribuzione)
    skf = KFold(n_splits=5, shuffle=True, random_state=random_stat)

    # Crea una lista per memorizzare gli errori RMSE per ciascun fold
    rmse_scores = []
    f1_scores = []
    balanced_accuracy = []
    y_test_all = []
    y_pred_all = []
    # Eseguiamo la Cross Validation manualmente
    for train_index, test_index in skf.split(X, y):
        print(test_index)
        # Dividi il dataset in training e test set per questo fold
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        print(len(y_train), len(y_test))
        class_1_test_indices = np.where(y_test == 1)[0]
        if len(class_1_test_indices) >= 400:
            to_remove_test = class_1_test_indices[:400]
        # else:
        #     to_remove_test = class_1_test_indices  # rimuovi quanti ne hai se < 500

        X_test = np.delete(X_test, to_remove_test, axis=0)
        y_test = np.delete(y_test, to_remove_test, axis=0)

        # -------- RIMUOVI 5000 esempi della classe 1 dal training set --------
        class_1_train_indices = np.where(y_train == 1)[0]
        if len(class_1_train_indices) >= 3000:
            to_remove_train = class_1_train_indices[:3000]
        # else:
        #     to_remove_train = class_1_train_indices  # rimuovi quanti ne hai se < 5000

        X_train = np.delete(X_train, to_remove_train, axis=0)
        y_train = np.delete(y_train, to_remove_train, axis=0)


        #model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=10, random_state=random_stat,tree_method='hist',device='cuda')
        #model = make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, tol=1e-3, random_state=random_stat))
        #model.fit(X_train, y_train)

        dtrain = xgb.DMatrix(X_train, label=y_train)

        # Set the model parameters for XGBoost
        params = {
            'objective': 'reg:squarederror',  # Regression task
            'eval_metric': 'rmse',  # Root mean square error
            'max_depth': 3,
            'learning_rate': 0.1,
            'silent': 1
        }

        # Train the initial model
        model = xgb.train(params, dtrain, num_boost_round=100)

        print(model)

        # Predici sui dati di test
        dtest = xgb.DMatrix(X_test)
        #y_pred = model.predict(X_test)
        y_pred = model.predict(dtest)
        print(y_pred)
        # Applica una soglia di 0.5 per classificare le previsioni come 0 o 1
        y_pred_classes = (y_pred > 0.5).astype(int)
        print(len([x for x in y_pred_classes if x == 1]))
        print(len([x for x in y_test if x == 1]))
        print(len([x for x in y_pred_classes if x == 0]))
        print(len([x for x in y_test if x == 0]))
        print('CONFUSION MATRIX')
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_classes).ravel()
        print('true negative', tn)
        print('false positive', fp)
        print('false negatives', fn)
        print('true positives', tp)
        rapp = tp / (tp + fn)
        rappn = tn / (fp + tn)
        print('predicted positives', rapp)
        print('predicted negatives', rappn)
        print(confusion_matrix(y_test, y_pred_classes))
        print('\n')
        print(len(y_pred_classes))
        print(len(y_test))
        print('\n\n')

        f1 = f1_score(y_test, y_pred_classes)
        print('f1',f1)
        f1_micro = f1_score(y_test, y_pred_classes,average='micro')
        print('micro',f1_micro)
        f1_macro = f1_score(y_test, y_pred_classes,average='macro')
        print('macro',f1_macro)
        f1_weighted = f1_score(y_test, y_pred_classes,average='weighted')
        print('weighted',f1_weighted)

        y_pred_all.extend(y_pred_classes)
        y_test_all.extend(y_test)
        f1_scores.append(f1)

        # Calcola l'RMSE per questo fold
        rmse = math.sqrt(mean_squared_error(y_test, y_pred))
        rmse_scores.append(rmse)
        balanced_accuracy = balanced_accuracy_score(y_test, y_pred_classes)

    # Calcola la media dell'RMSE sui vari fold
    mean_rmse = np.mean(rmse_scores)
    print(f'Mean RMSE (Cross Validation): {mean_rmse}')
    mean_rmse = np.mean(f1_scores)
    print(f'Mean F1 (Cross Validation): {mean_rmse}')
    print(f1_score(y_test_all, y_pred_all))
    mean_rmse = np.mean(balanced_accuracy)
    print(f'Mean balanced_accuracy (Cross Validation): {mean_rmse}')

def train(X,y,scaler=False):




    params = None
    #modello = make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, tol=1e-3, random_state=random_stat))
    modello = SGDRegressor(random_state=random_stat)

    if scaler:
        X = scaler_0.fit_transform(X)
        #X_test = scaler_0.transform(X_test)

    modello.fit(X, y)



    return modello


def select_random_samples(model, X, y_true, n_samples=1000):
    # Seleziona indici casuali senza ripetizione
    indices = np.random.choice(len(X), size=n_samples, replace=False)
    #indices = np.where(y_true == 0)[0]
    #indices = np.random.choice(indices, size=n_samples, replace=False)

    # Estrai i campioni e le etichette corrispondenti
    selected_X = X[indices]
    selected_y = y_true[indices]
    return selected_X, selected_y, indices

def select_uncertain_samples(model, X_pool, y_true, n_samples=1000,random_sample=False):
    # Predict the output for each point in the pool
    #dpool = xgb.DMatrix(X_pool)
    if random_sample:
        selected_X, selected_y, indices = select_random_samples(model, X_pool, y_true, n_samples)
    else:
        selected_X, selected_y, indices = X_pool, y_true,np.arange(len(X_pool))
    act_l = False
    if act_l:
        y_pred = model.predict(X_pool)

        # Calculate residuals (absolute error)
        residuals = np.abs(y_pred - y_true)  # Measure how far each point is from the mean prediction
        uncertain_indices = np.argsort(residuals)
        uncertain_indices = uncertain_indices.tolist()[-n_samples:]# Indices of the most uncertain points
        return X_pool[uncertain_indices],y_true[uncertain_indices], uncertain_indices

    y_pred = model.predict(selected_X)
    residuals = np.abs(y_pred - selected_y)  # Measure how far each point is from the mean prediction -- y_pred è la prediione, selected_y è la label dell'essere umano
    #print(residuals)
    valid_mask = residuals > 0.5
    filtered_indices = np.array(indices)[valid_mask]
    print('FILTERED:',len(filtered_indices))
    print(residuals)
    print(filtered_indices)
    print(selected_y)
    filtered_X = selected_X[valid_mask]
    filtered_y = selected_y[valid_mask]

    return filtered_X,filtered_y,filtered_indices


    # Select the most uncertain samples from the pool
def onlineTraining(model,X_online,y_online,scaler=False,random_sample=True):
    print('ingresso online')
    # Select the most uncertain samples from the pool
    uncertain_X,uncertain_y, uncertain_indices = select_uncertain_samples(model, X_online,y_online,random_sample=random_sample)
    #uncertain_X,uncertain_y, uncertain_indices = select_random_samples(model, X_online,y_online)

    # s = StandardScaler()
    # sgdclassifier
    if scaler:
        scaler_0.partial_fit(uncertain_X)
        uncertain_X = scaler_0.transform(uncertain_X)

    for x,y in zip(uncertain_X, uncertain_y):
        x = np.expand_dims(x, axis=0)
        model.partial_fit(x, [y])

    return model









def random_pick_test_set(queries = None,size_test=10,cutoff=5):
    facts = load_facts()
    if queries:
        facts = facts[facts['qid'].isin(queries)]
    #facts = facts.groupby('qid').filter(lambda x: len(x) > cutoff)
    qid_strato_counts = (
        facts.groupby('qid')['stratum']
        .nunique()
    )
    qid_pred_counts = (
        facts.groupby('qid')['pred']
        .nunique()
    )

    # Filtra quelli che hanno almeno 3 strati diversi
    qid_with_variety = qid_strato_counts[qid_strato_counts >= 1]
    qid_with_variety = qid_with_variety[qid_pred_counts >= 6]
    #top_10_qid = qid_with_variety.sort_values(ascending=False).head(200).index.tolist()
    top_10_qid = qid_with_variety.sort_values(ascending=False).head(200).index.tolist()
    random.shuffle(top_10_qid)
    top_10_qid = top_10_qid[:50]

    # Prendi i top 10 per variabilità (cioè che hanno più strati diversi)

    # Prendi i 10 qid con la maggiore variabilità


    queries = facts['qid'].unique().tolist()
    t = [x for x in queries if x not in top_10_qid]
    # random.shuffle(queries)
    # test_queries = queries[0:size_test]
    # return test_queries,queries[size_test::]
    return top_10_qid,t


def generate_cards_online(cutoff=5, model=None, test_queries=[], run=None, concatenated_embeddings=None, replaced_runs=False):
    def select_five_predicates(group):

        seen_predicates = set()
        selected_rows = []
        if replaced_runs:
            for _, row in group.iterrows():
                seen_predicates.add(row['predicate'])
                selected_rows.append(row)
                if len(selected_rows) == cutoff:
                    break
            return pd.DataFrame(selected_rows)

        for _, row in group.iterrows():
            if row['predicate'] not in seen_predicates:
                seen_predicates.add(row['predicate'])
            selected_rows.append(row)
            if len(seen_predicates) == cutoff:
                break

        return pd.DataFrame(selected_rows) if len(seen_predicates) == cutoff else pd.DataFrame()

    def filter_semantic_duplicates_by_qid(df):
        cleaned_dfs = []

        for qid, group in df.groupby(['qid', 'model']):
            to_del = set()

            x_sorted = group.sort_values('rank')
            obj_groups = x_sorted.groupby('object_mod')['predicate'].apply(list)
            rank_groups = x_sorted.groupby('object_mod')['rank'].apply(list)

            for preds, ranks in zip(obj_groups, rank_groups):
                for i, (p, r) in enumerate(zip(preds, ranks)):
                    for j, (p1, r1) in enumerate(zip(preds, ranks)):
                        if j > i:
                            tok_p = p.split('/')[-1].lower()
                            tok_p1 = p1.split('/')[-1].lower()
                            # confronto su token, se overlap di almeno 5 caratteri
                            subs = [tok_p[i:i + 4] for i in range(len(tok_p) - 3)]
                            subs1 = [tok_p1[i:i + 4] for i in range(len(tok_p1) - 3)]
                            if len(set(subs).intersection(set(subs1))) > 1:
                                # elimina quello col rank più alto
                                if r > r1:
                                    to_del.add(r)
                                else:
                                    to_del.add(r1)

            group_filtered = group[~group['rank'].isin(to_del)]
            group_filtered.loc[:, 'rank'] = range(1, len(group_filtered) + 1)
            cleaned_dfs.append(group_filtered)

        return pd.concat(cleaned_dfs, ignore_index=True)

    def keep_group(x):
        x_sorted = x.sort_values('rank')
        preds = []
        c = 0
        if x_sorted.shape[0] > cutoff:
            while len(preds) < cutoff:
                preds = x_sorted['predicate'].head(cutoff + c).unique().tolist()
                c += 1
            if len(preds) >= cutoff:
                x_sorted = x_sorted.head(cutoff + c - 1)

        return x_sorted.shape[0] >= cutoff and (x_sorted['prediction'] <= 0.5).any() and len(
            x_sorted['predicate'].unique().tolist()) >= cutoff





    def mark_replace(group):
        replace_flag = (group['prediction'] < 0.5).all()

        # if group['entity'].unique().tolist()[0] == '<dbpedia:Expresso_Bongo>':
        #     breakpoint()
        # Concatena tutti gli 'object' in una stringa
        concatenated_objects = ' | '.join(group['object'].astype(str))[0:70]

        concatenated_rank = ' | '.join(group['rank'].astype(str))
        concatenated_score = ' | '.join(group['score'].astype(str))
        concatenated_prediction = list(group['prediction'].values)
        concatenated_ids = ' | '.join(group['id'].astype(str))
        concatenated_emb = list(group['triple_embedding'].values)

        # Costruisce un DataFrame con un'unica riga rappresentativa
        return pd.DataFrame({
            'qid': [group['qid'].iloc[0]],
            'model': [group['model'].iloc[0]],
            'entity': [group['entity'].iloc[0]],
            'predicate': [group['predicate'].iloc[0]],
            'object': [concatenated_objects],
            'id': [concatenated_ids],
            'score': [concatenated_score],
            'rank': [concatenated_rank],
            'triple_embedding': [concatenated_emb],
            'prediction': [concatenated_prediction],
            'replace': [replace_flag]
        })

    X, _ = createDatasetTransE(concatenated_embeddings, None)
    y_pred = model.predict(X)
    for emb, y in zip(concatenated_embeddings, y_pred):
        emb['prediction'] = y
    embedding_df = pd.DataFrame(concatenated_embeddings)
    run["id"] = run["id"].astype(str)
    embedding_df["id"] = embedding_df["id"].astype(str)
    run_merged_left = run.merge(embedding_df, on=['id'], how='left')

    run_merged_left = prettify_cards(run_merged_left, replaced_runs)
    run_merged_left = filter_semantic_duplicates_by_qid(run_merged_left)
    run_merged_left.to_csv(f'{path_root}/data/facts/run_merged_left.csv')

    # drop queries with less than cutoff columns and whose predictions are all higher than 0.5
    qids_test = pd.read_csv(f'{path_root}/data/facts/original_00.csv')
    qids_test = qids_test[['qid', 'model']].drop_duplicates().values
    qids_test = [tuple(v) for v in qids_test]

    if not replaced_runs:
        cards_original = (
            run_merged_left
            .groupby(['qid', 'model'], group_keys=False)
            .apply(lambda x: x.sort_values('rank'))
        )
    else:
        # per replaced_rerank: scommenta
        cards_original = (
            run_merged_left
            .groupby(['qid', 'model'], group_keys=False)
            .apply(lambda x: x.sort_values('rank'))
        )

    cards_original = cards_original[cards_original.apply(lambda row: tuple([row['qid'], row['model']]) in qids_test, axis=1)]

    print(len(cards_original[['qid', 'model']].drop_duplicates()))
    cards_original = cards_original.groupby(['qid', 'model'], group_keys=False).apply(select_five_predicates)
    print(len(cards_original[['qid', 'model']].drop_duplicates()))

    # tengo tante righe tante sono necessarie per avere 5 predicati

    # vedo che predicati devo rimpiazzare (e.g., se tutti i children hanno prob inferiore a 0.5)
    #
    if not replaced_runs:
        cards_original = cards_original.groupby(['qid', 'model', 'entity', 'predicate'], group_keys=False).apply(
            mark_replace)
    else:
        cards_original = cards_original.groupby(['qid', 'entity', 'model', 'id', 'rank'], group_keys=False).apply(
            mark_replace)

    print(len(cards_original[['qid', 'model']].drop_duplicates()))

    cards_original = (
        cards_original
        .groupby(['qid', 'model'], group_keys=False)
        .apply(lambda x: x.sort_values('rank').head(1000))
    )
    print(len(cards_original[['qid', 'model']].drop_duplicates()))



    return cards_original


def generate_cards(cutoff=5,model=None,test_queries = [],run=None,concatenated_embeddings=None,replaced_runs=False):
    def select_five_predicates(group):

        seen_predicates = set()
        selected_rows = []
        if replaced_runs:
            for _, row in group.iterrows():
                seen_predicates.add(row['predicate'])
                selected_rows.append(row)
                if len(selected_rows) == cutoff:
                    break
            return pd.DataFrame(selected_rows)

        for _, row in group.iterrows():
            if row['predicate'] not in seen_predicates:
                seen_predicates.add(row['predicate'])
            selected_rows.append(row)
            if len(seen_predicates) == cutoff:
                break

        return pd.DataFrame(selected_rows) if len(seen_predicates) == cutoff else pd.DataFrame()

    def filter_semantic_duplicates_by_qid(df):
        cleaned_dfs = []

        for qid, group in df.groupby(['qid','model']):
            to_del = set()

            x_sorted = group.sort_values('rank')
            obj_groups = x_sorted.groupby('object_mod')['predicate'].apply(list)
            rank_groups = x_sorted.groupby('object_mod')['rank'].apply(list)

            for preds, ranks in zip(obj_groups, rank_groups):
                for i, (p, r) in enumerate(zip(preds, ranks)):
                    for j, (p1, r1) in enumerate(zip(preds, ranks)):
                        if j>i:
                            tok_p = p.split('/')[-1].lower()
                            tok_p1 = p1.split('/')[-1].lower()
                            # confronto su token, se overlap di almeno 5 caratteri
                            subs = [tok_p[i:i+4] for i in range(len(tok_p) - 3)]
                            subs1 = [tok_p1[i:i+4] for i in range(len(tok_p1) - 3)]
                            if len(set(subs).intersection(set(subs1))) > 1:
                                # elimina quello col rank più alto
                                if r > r1:
                                    to_del.add(r)
                                else:
                                    to_del.add(r1)

            group_filtered = group[~group['rank'].isin(to_del)]
            group_filtered.loc[:, 'rank'] = range(1, len(group_filtered) + 1)
            cleaned_dfs.append(group_filtered)

        return pd.concat(cleaned_dfs, ignore_index=True)

    def keep_group(x):
        x_sorted = x.sort_values('rank')
        preds = []
        c = 0
        if x_sorted.shape[0] > cutoff:
            while len(preds) < cutoff:
                preds = x_sorted['predicate'].head(cutoff + c).unique().tolist()
                c += 1
            if len(preds) >= cutoff:
                x_sorted = x_sorted.head(cutoff + c - 1)

        return x_sorted.shape[0] >= cutoff and (x_sorted['prediction'] <= 0.5).any() and len(x_sorted['predicate'].unique().tolist()) >= cutoff

    def replace_low_predictions(cards_original, df, cutoff=5):

        # Seleziona righe non corrette nei top-k (prediction <= 0.5)
        #rows_not_correct = cards_original[cards_original['prediction'] <= 0.5]
        rows_not_correct = cards_original[cards_original['replace'] == True]
        rows_correct = cards_original[cards_original['replace'] == False]
        # groups = []
        # for (o_key, o_group) in cards_original.groupby(['qid', 'model']):
        #     preds = []
        #     c = 0
        #     while len(preds) < cutoff:
        #         preds = o_group['predicate'].head(cutoff + c).unique().tolist()
        #         c += 1
        #     if len(preds) >= cutoff:
        #         groups.append(o_group.head(cutoff + c - 1))
        # gr = pd.concat(groups, ignore_index=True)
        # Candidati alla sostituzione (prediction > 0.5 e rank > cutoff)
        #rows_to_replace = df[(df['prediction'] > 0.5) & (df['rank'] > cutoff)].copy()

        rows_to_replace = df[(df['prediction'] > 0.5)].copy()
        if not replaced_runs:
            rows_to_replace = rows_to_replace.groupby(['qid', 'model', 'entity', 'predicate'], group_keys=False).apply(
                mark_replace)
        else:
            rows_to_replace = rows_to_replace.groupby(['qid', 'model', 'entity', 'rank'], group_keys=False).apply(
                mark_replace)


        # Per tenere traccia dei candidati già usati
        used_indices = []
        replacements = []

        for idx, row in rows_not_correct.iterrows():
            if row['qid'] == 'INEX_LD-2010057' and row['model'] == 'ranking_imp_t100_d2_cv':
                print(row)
                breakpoint()

            qid = row['qid']

            rows_correct_mq = rows_correct[(rows_correct['qid'] == qid) & (rows_correct['model'] == row['model'])]['rank'].tolist()
            rows_correct_mq = [int(intero.strip()) for lista_rank in rows_correct_mq for intero in lista_rank.split(' | ')]
            candidates = rows_to_replace[(rows_to_replace['qid'] == qid) & (rows_to_replace['model'] == row['model']) ]
            # candidates = candidates[(~(candidates['rank'].isin(rows_correct_mq)))]
            if len(rows_correct_mq) > 0:
                # Funzione di filtro
                def is_valid(rank_str, rows_correct_mq):
                    ranks = map(int, rank_str.split('|'))
                    return not any(r in rows_correct_mq for r in ranks)

                # Applichiamo la funzione a ogni riga
                candidates = candidates[candidates['rank'].apply(lambda x: is_valid(x, rows_correct_mq))]
            rows_to_drop = []
            for j, r in candidates.iterrows():
                for idd in r['id'].split('|'):
                    if tuple([idd.strip(),r['model']]) in used_indices:
                        rows_to_drop.append(r['id'])

            candidates = candidates[~candidates['id'].isin(rows_to_drop)]

            #candidates = candidates[~candidates.apply(lambda r: tuple([str(r['id']), r['model']]) in used_indices, axis=1)]



            # if row['entity'] == 'Tribe_of_Judah' and row['model'] == 'relin':
            #     breakpoint()
            if not candidates.empty:
                candidates = candidates.sort_values(['rank'])
                candidates['max_rank'] = candidates['rank'].apply(lambda x: max(map(int, x.split(' | '))))
                candidates['max_score'] = candidates['prediction'].apply(lambda x: max(x))
                max_rank_cand = candidates[candidates['max_rank'] < 20]
                if max_rank_cand.shape[0] > 10000:
                    replacement = max_rank_cand[max_rank_cand['max_score'] == max_rank_cand['max_score'].max()].iloc[[0]].iloc[0]
                else:
                    preds_cands = candidates['predicate'].unique().tolist()
                    pred = row['predicate']
                    preds_sem_sim = []
                    subs1 = [pred[i:i + 4] for i in range(len(pred) - 3)]

                    for p in preds_cands:
                        subs = [p[i:i + 4] for i in range(len(p) - 3)]
                        preds_sem_sim.append(len(set(subs).intersection(set(subs1))))

                    idx = np.argmax(preds_sem_sim)
                    replacement = candidates.iloc[idx]
                idxs = replacement['id'].split('|')
                for i in idxs:
                    used_indices.append(tuple([str(i).strip(),row['model']]))
                replacement = replacement.copy()
                replacement['rank'] = row['rank']
                replacement['replace'] = row['replace']
                replacement['replaced'] = True
                replacement['original_index'] = idx
                replacements.append(replacement)
            else:
                row['replaced'] = False
                row['original_index'] = idx
                replacements.append(row)

        # Ora prendi le righe "buone" già presenti
        #rows_kept = cards_original[cards_original['prediction'] > 0.5].copy()
        rows_kept = cards_original[cards_original['replace'] == False].copy()
        rows_kept['replaced'] = False
        rows_kept['original_index'] = rows_kept.index

        # Costruisci il nuovo DataFrame sostituito
        cards_replaced = pd.concat([rows_kept, pd.DataFrame(replacements)], ignore_index=True)
        cards_replaced = (
            cards_replaced
            .groupby(['qid', 'model'], group_keys=False)
            .apply(lambda x: x.sort_values('rank'))
        )

        cards_replaced = cards_replaced.drop_duplicates(subset=['qid','model' ,'entity','predicate','object'], keep='first')

        return cards_replaced

    def mark_replace(group):
        replace_flag = (group['prediction'] < 0.5).all()

        # if group['entity'].unique().tolist()[0] == '<dbpedia:Expresso_Bongo>':
        #     breakpoint()
        # Concatena tutti gli 'object' in una stringa
        concatenated_objects = ' | '.join(group['object'].astype(str))[0:70]

        concatenated_rank = ' | '.join(group['rank'].astype(str))
        concatenated_score = ' | '.join(group['score'].astype(str))
        concatenated_prediction = list(group['prediction'].values)
        concatenated_ids = ' | '.join(group['id'].astype(str))
        concatenated_emb = list(group['triple_embedding'].values)

        # Costruisce un DataFrame con un'unica riga rappresentativa
        return pd.DataFrame({
            'qid': [group['qid'].iloc[0]],
            'model': [group['model'].iloc[0]],
            'entity': [group['entity'].iloc[0]],
            'predicate': [group['predicate'].iloc[0]],
            'object': [concatenated_objects],
            'id': [concatenated_ids],
            'score': [concatenated_score],
            'rank': [concatenated_rank],
            'triple_embedding': [concatenated_emb],
            'prediction': [concatenated_prediction],
            'replace': [replace_flag]
        })



    X, _ = createDatasetTransE(concatenated_embeddings, None)
    y_pred = model.predict(X)
    for emb,y in zip(concatenated_embeddings, y_pred):
        emb['prediction'] = y
    embedding_df = pd.DataFrame(concatenated_embeddings)
    run["id"] = run["id"].astype(str)
    embedding_df["id"] = embedding_df["id"].astype(str)
    run_merged_left = run.merge(embedding_df, on=['id'], how='left')

    run_merged_left = prettify_cards(run_merged_left,replaced_runs)
    run_merged_left = filter_semantic_duplicates_by_qid(run_merged_left)
    run_merged_left.to_csv(f'{path_root}/data/facts/run_merged_left.csv')
    runa1 = f'{path_root}/data/facts/original/all_runs.run'
    runa1 = readRunFact(runa1)
    runa1 = runa1.merge(embedding_df, on=['id'], how='left')

    runa1 = prettify_cards(runa1, replaced_runs)
    runa1 = filter_semantic_duplicates_by_qid(runa1)

    # drop queries with less than cutoff columns and whose predictions are all higher than 0.5
    tups = run_merged_left[['qid','model']].drop_duplicates().values.tolist()
    qids_test = pd.read_csv(f'{path_root}/data/facts/original_00.csv')
    qids_test = qids_test[['qid', 'model']].drop_duplicates().values
    qids_test = [tuple(v) for v in qids_test]


    if not replaced_runs:
        cards_original = (
            run_merged_left
            .groupby(['qid','model'], group_keys=False)
            .filter(keep_group)
            .groupby(['qid','model'], group_keys=False)
            .apply(lambda x: x.sort_values('rank'))
        )
    else:
    # per replaced_rerank: scommenta
        cards_original = (
            run_merged_left
            .groupby(['qid','model'], group_keys=False)
            .apply(lambda x: x.sort_values('rank'))
        )

    tups2 = cards_original[['qid','model']].drop_duplicates().values.tolist()
    diff = [tuple(t) for t in tups if t not in tups2]

    diff = [tuple(d) for d in diff if d in qids_test]


    print(len(cards_original[['qid', 'model']].drop_duplicates()))
    cards_original = cards_original.groupby(['qid', 'model'], group_keys=False).apply(select_five_predicates)
    print(len(cards_original[['qid', 'model']].drop_duplicates()))

    # tengo tante righe tante sono necessarie per avere 5 predicati

    # vedo che predicati devo rimpiazzare (e.g., se tutti i children hanno prob inferiore a 0.5)
    #
    if not replaced_runs:
        cards_original = cards_original.groupby(['qid', 'model', 'entity', 'predicate'], group_keys=False).apply(
            mark_replace)
        mask = cards_original.groupby(['qid', 'model'])['replace'].transform(lambda x: x.any())
        cards_original = cards_original[mask].reset_index(drop=True)
    else:
        cards_original = cards_original.groupby(['qid','entity', 'model','id','rank'], group_keys=False).apply(
            mark_replace)

    print(len(cards_original[['qid', 'model']].drop_duplicates()))


    cards_original = (
        cards_original
        .groupby(['qid', 'model'], group_keys=False)
        .apply(lambda x: x.sort_values('rank').head(1000))
    )
    print(len(cards_original[['qid', 'model']].drop_duplicates()))

    cards_replaced = replace_low_predictions(cards_original, run_merged_left, cutoff=cutoff)
    cards_replaced = (
        cards_replaced
        .sort_values(['qid','model', 'rank'])  # ordina globalmente prima
        .groupby(['qid','model'], group_keys=False)
        .head(1000)
    )
    print(len(cards_original[['qid', 'model']].drop_duplicates()))
    print(len(cards_replaced[['qid', 'model']].drop_duplicates()))

    # if not test:
    #     cards_replaced = cards_replaced[~cards_replaced['qid'].isin(test_queries)]
    # else:
    #     cards_replaced = cards_replaced[cards_replaced['qid'].isin(test_queries)]

    #invalid_queries = cards_removed['qid'].unique().tolist()
    invalid_queries = []

    def has_conflict(group):
        return ((group['replaced'] == False) & (group['replace'] == True)).any()

    # Trova i gruppi con conflitto
    conflicting_groups = cards_replaced.groupby(['qid', 'model']).filter(has_conflict)[
        ['qid', 'model']].drop_duplicates().values.tolist()

    # Converte in tuple per confronto
    conflicting_pairs = set(map(tuple, conflicting_groups))

    # Filtra fuori quei gruppi sia da cards_replaced che da cards_original
    cards_replaced0 = cards_replaced[~cards_replaced[['qid', 'model']].apply(tuple, axis=1).isin(conflicting_pairs)]
    cards_original0 = cards_original[~cards_original[['qid', 'model']].apply(tuple, axis=1).isin(conflicting_pairs)]

    # print(len(cards_original[['qid', 'model']].drop_duplicates()))
    # print(len(cards_replaced[['qid', 'model']].drop_duplicates()))
    #print('return')
    return cards_original,cards_replaced,invalid_queries

import re
def prettify_cards(card,replaced_runs=False):
    card['object'] = card['object'].map(
        lambda x: str(x).replace('<dbpedia:', '').replace('>', '').replace('http://dbpedia.org/resource/',''))
    card['object_mod'] = card['object'].map(
        lambda x: re.sub(r'[^a-zA-Z0-9]', ' ', str(x)
                         .replace('<dbpedia:', '')
                         .replace('>', '')
                         .replace('http://dbpedia.org/resource/', '')
                         ).strip()
    )
    if not replaced_runs:
        card['entity'] = card['entity'].map(
            lambda x: str(x).replace('<dbpedia:', '').replace('>', '').replace('http://dbpedia.org/resource/',''))

    card['predicate'] = card['predicate'].map(
        lambda x: str(x).replace('<dbpedia:', '').replace('>', '').replace('http://dbpedia.org/', '').split('/')[-1])

    return card
    # Save the model after each update (checkpointing)
    #model.save_model('xgb_model_checkpoint.model')

    # The model is now updated with the new data!

import pickle
def train_offline(online=False, test=False):
    """This method trains offline ALADDIN model and saves it in facts folder"""
    # create dataset and split
    embeddings_path = f'{path_root}/data/facts/aladdin/offline_embeddings.pkl'
    kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
    concatenated_embeddings, labels_data = transE(kg_path=kg_path, embeddings_path=embeddings_path)

    X, y = createDatasetTransE(concatenated_embeddings, labels_data)
    X_online, y_online, X, y, X_test, y_test = splitData(X, y, online=online, test=test)
    # the model trained offline: no need to test X_online anymore

    model = train(X, y)
    print('saving model')
    with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved successfully.")


def main(online=False,test=False,scaler=False,predict=True,method='relin'): # online is for test
    # create dataset and split
    embeddings_path = f'{path_root}/data/facts/aladdin/offline_embeddings.pkl'
    kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
    concatenated_embeddings, labels_data = transE(kg_path=kg_path,embeddings_path=embeddings_path)

    X, y = createDatasetTransE(concatenated_embeddings, labels_data)
    X_online,y_online,X,y,X_test,y_test = splitData(X, y, online=online,test=test)
    # the model trained offline: no need to test X_online anymore

    model = train(X,y)
    print('saving model')
    with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved successfully.")


    if predict:
        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred > 0.5).astype(int)
        print_data(y_test,y_pred, y_pred_classes)

    # questo è per testare
    if online and predict:
        print('online')
        model = onlineTraining(model,X_online,y_online)
        print('saving model')
        with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_online.pkl', 'wb') as f:
            pickle.dump(model, f)
        print("Model saved successfully.")
        print(model)
        if scaler:
            X_test = scaler_0.transform(X_test)
        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred > 0.5).astype(int)
        print_data(y_test,y_pred, y_pred_classes)


    # test_set,training_set = random_pick_test_set()
    # transE sui facts
    path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'
    embeddings_path = f'{path_root}/data/facts/aladdin/online_all_embeddings.pkl'
    concatenated_embeddings, _ = transE(kg_path=path_emb,embeddings_path=embeddings_path,labels=False)
    run_path = f'{path_root}/data/facts/original/all_runs.run'
    run = readRunFact(run_path)


    open_terminal = True
    c = 0
    while open_terminal and c < 500:
        c+=1
        original, replaced, invalid_queries = generate_cards(model=model, test_queries=[], run=run,
                                                             concatenated_embeddings=concatenated_embeddings)
        qid_model_counts = original.groupby('qid')['model'].nunique()

        # Filtra qid che appaiono in almeno 4 modelli
        valid_qids = qid_model_counts[qid_model_counts >= 4].index.tolist()
        valid_qids = qid_model_counts[qid_model_counts > 1].index.tolist()
        valid_qids = list(set(valid_qids))
        test_set, _ = random_pick_test_set(valid_qids)
        training_set = original[~original['qid'].isin(test_set)]['qid'].unique().tolist()
        print(test_set)


        # keep standardinput open and perform online learning
        quer = [x for x in training_set if x not in invalid_queries]
        query_sel = random.choice(quer)
        model_sel = random.choice(
            ['relin', 'ranking_imp_t100_d2_cv', 'ranking_utility_t100_d3_cv', 'ranking_rel_t100_d2_cv'])
        card_original = original[(original['qid'] == query_sel) & (original['model'] == model_sel)].sort_values(by='rank')
        card_replaced = replaced[(replaced['qid'] == query_sel) & (replaced['model'] == model_sel)].sort_values(by='rank')
        while card_original.shape[0] == 0:
            quer = [x for x in training_set if x not in invalid_queries]
            query_sel = random.choice(quer)
            card_original = original[(original['qid'] == query_sel) & (original['model'] == model_sel)].sort_values(by='rank')
            card_replaced = replaced[(replaced['qid'] == query_sel) & (replaced['model'] == model_sel)].sort_values(by='rank')

        print('which card is better?')
        print("CARD A : ", card_original['entity'].unique().tolist()[0])
        for i, row in card_original.iterrows():
            print(f'{row["predicate"]}: {row["object"]}')

        print('---------------------------------------')
        print("CARD B : ", card_replaced['entity'].unique().tolist()[0])
        for i, row in card_replaced.iterrows():
            print(f'{row["predicate"]}: {row["object"]}')

        # Ask for user input
        user_choice = 'A'

        while user_choice not in ['A', 'B','C','D']:
            user_choice = input("Your choice (A/B): ").strip().upper()
            if user_choice not in ['A', 'B']:
                print("Invalid input. Please type A or B.")

        # Do something with the user choice
        if user_choice == 'A':
            print("You chose CARD A.")
        else:
            print("You chose CARD B.")

        indices = card_replaced[card_replaced['replaced'] == True]['rank'].tolist()
        if user_choice == 'A':
            ones = card_original[card_original['rank'].isin(indices)]['triple_embedding'].tolist()[0]
            zeros = card_replaced[card_replaced['rank'].isin(indices)]['triple_embedding'].tolist()[0]
        elif user_choice == 'B':
            ones = card_replaced[card_replaced['rank'].isin(indices)]['triple_embedding'].tolist()[0]
            zeros = card_original[card_original['rank'].isin(indices)]['triple_embedding'].tolist()[0]
        elif user_choice == 'C':
            ones = card_replaced[card_replaced['rank'].isin(indices)]['triple_embedding'].tolist()[0]
            ones.extend(card_original[card_original['rank'].isin(indices)]['triple_embedding'].tolist()[0])
            zeros = []
        elif user_choice == 'D':
            zeros = card_replaced[card_replaced['rank'].isin(indices)]['triple_embedding'].tolist()[0]
            zeros.extend(card_original[card_original['rank'].isin(indices)]['triple_embedding'].tolist()[0])
            ones = []
        print('online')
        X = np.array(ones + zeros)
        y = np.array([1] * len(ones) + [0] * len(zeros),dtype=int)
        shuffle_indices = np.random.permutation(len(X))
        X = X[shuffle_indices]
        y = y[shuffle_indices]
        print(X.shape)
        print(y.shape)
        print(type(y))
        print(y)
        model = onlineTraining(model, X, y,random_sample=False)
        print('saving model')
        with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_online.pkl', 'wb') as f:
            pickle.dump(model, f)
        print("Model saved successfully.")
        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred > 0.5).astype(int)
        print_data(y_test, y_pred, y_pred_classes)




def concat_runs():

    # create a unique single run from the four selected

    run_path = f'{path_root}/data/facts/original/all_runs.run'
    run_all = None
    for rp in os.listdir(f'{path_root}/data/facts/original/'):
        if not '.DS_Store' in rp:
            rp = f'{path_root}/data/facts/original/' + rp
            run = readRunFact(rp)
            if run_all is None:
                run_all = run
            else:
                run_all = pd.concat([run_all, run])
    run_all.to_csv(run_path, index=False, sep='\t')








def main_aladdin():
    # first the model is trained offline
    train_offline(online=False, test=True)


if __name__ == '__main__':
    if not os.path.exists(f'{path_root}/data/facts/original/all_runs.run'):
        concat_runs()

    main_aladdin()




