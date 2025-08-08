
import os.path
from collections import Counter

import ir_measures
from ir_measures import nDCG
import networkx as nx
import pandas as pd
import json
from node2vec import Node2Vec
import numpy as np
from tqdm import tqdm
from scipy.stats import kendalltau, ttest_rel
import argparse
import random
import torch
#import transformers
#from transformers import DistilBertTokenizer, DistilBertModel
from gensim.models import Word2Vec
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, f1_score, balanced_accuracy_score, confusion_matrix, accuracy_score, \
    precision_score, recall_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, MaxAbsScaler
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
import xgboost as xgb
scaler_0 = StandardScaler()
random_stat = 42
random.seed(random_stat)         # Python's built-in random
np.random.seed(random_stat)
#path_root = '/home/ims/irrera/entitycards'
path_root = '.'
import pickle
import sys
def should_keep(group):
    # Condizione 1: escludi gruppi con almeno una riga replaced=False e replace=True
    if ((group['replaced'] == False) & (group['replace'] == True)).any():
        return True
    # Condizione 2: escludi gruppi dove tutte le righe sono replaced=False e replace=False
    if ((group['replaced'] == False) & (group['replace'] == False)).all():
        return True
    return False

from aladdin import createDatasetTransE, path_root, readRunFact, transE, generate_cards_online, splitData, \
    generate_cards, print_data, train


def getnDCGPerQuery(runtype,qrels_file=None,run_path=None):
    run_path = f'{run_path}/{runtype}/'
    ndcg_obj_5 = {}
    ndcg_obj_10 = {}
    ndcg_obj_100 = {}
    for runf in os.listdir(run_path):
        run_file = os.path.join(run_path, runf)
        if (runtype == 'original' or '_final' in run_file or '_rerank' in run_file) and ".DS" not in run_file and 'all' not in run_file:
            qrels = list(ir_measures.read_trec_qrels(qrels_file))
            print('qrels fatte')
            print(run_file)
            run = list(ir_measures.read_trec_run(run_file))
            ndcg_scores_5,ndcg_scores_10,ndcg_scores_100 = {},{},{}
            # 🔹 Calcolare NDCG@10 per ogni query
            measures = ir_measures.iter_calc([nDCG @ 5, nDCG @ 10, nDCG @ 100], qrels, run)
            for m in measures:
                if m.measure == nDCG@5:
                    ndcg_scores_5[m.query_id] = m.value
                elif m.measure == nDCG@10:
                    ndcg_scores_10[m.query_id] = m.value
                elif m.measure == nDCG@100:
                    ndcg_scores_100[m.query_id] = m.value

            ndcg_obj_5[runf.replace('_filtered_final','').replace('_filtered','').replace('_rerank','').replace('_f','')] = ndcg_scores_5
            ndcg_obj_10[runf.replace('_filtered_final','').replace('_filtered','').replace('_rerank','').replace('_f','')] = ndcg_scores_10
            ndcg_obj_100[runf.replace('_filtered_final', '').replace('_filtered', '').replace('_rerank','').replace('_f','')] = ndcg_scores_100
    return ndcg_obj_5,ndcg_obj_10,ndcg_obj_100

def coehnsd(group1,group2):
    group1 = np.array(group1)
    group2 = np.array(group2)

    if len(group1) != len(group2):
        raise ValueError("The two groups must be of the same length.")

    mean1 = np.mean(group1)
    mean2 = np.mean(group2)
    std1 = np.std(group1, ddof=1)
    std2 = np.std(group2, ddof=1)

    pooled_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)

    d = abs((mean1 - mean2) / pooled_std)
    return d


def compute_coehns_d(runtype='rerank',qrels=None,run_original=None,run_rerank=None):
    """
    Compute Cohen's d for two groups of equal size.

    Parameters:
    - group1, group2: Lists or numpy arrays of equal length

    Returns:
    - cohen_d: float, the effect size
    """

    filtered_5, filtered_10, filtered_100 = getnDCGPerQuery('original', qrels, run_original)
    final_5, final_10, final_100 = getnDCGPerQuery(runtype, qrels, run_rerank)


    for key in list(final_10.keys()):
        print('model: ', key)

        filtered_vals_5, filtered_vals_10, filtered_vals_100 = [], [],[]
        final_vals_5, final_vals_10, final_vals_100 = [], [],[]
        for q in list(filtered_10[key].keys()):
            filtered_vals_5.append(filtered_5[key][q])
            filtered_vals_10.append(filtered_10[key][q])
            filtered_vals_100.append(filtered_100[key][q])
            final_vals_5.append(final_5[key][q])
            final_vals_10.append(final_10[key][q])
            final_vals_100.append(final_100[key][q])



        d_5 = coehnsd(filtered_vals_5, final_vals_5)
        print(f'coehns d at cutoff 5 {d_5}')
        d_10 = coehnsd(filtered_vals_10, final_vals_10)
        print(f'coehns d at cutoff 10 {d_10}')
        d_100 = coehnsd(filtered_vals_100, final_vals_100)
        print(f'coehns d at cutoff 100 {d_100}')


def defect_detection():

    """In this method we analyse the performances of aladdin online and offline"""

    embeddings_path = f'{path_root}/data/facts/aladdin/offline_embeddings.pkl'
    kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
    concatenated_embeddings, labels_data = transE(kg_path=kg_path, embeddings_path=embeddings_path)

    X, y = createDatasetTransE(concatenated_embeddings, labels_data)
    X_online, y_online, X, y, X_test, y_test = splitData(X, y, online=False, test=True)

    with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model saved successfully.")

    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype(int)
    f1, micro, macro, weighted, rmse, balanced = print_data(y_test, y_pred, y_pred_classes)
    print('offline performances')
    print(f'f1: {f1}')
    print(f'micro f1: {micro}')
    print(f'macro f1: {macro}')
    print(f'weighted f1: {weighted}')
    print(f'rmse: {rmse}')
    print(f'balanced: {balanced}')

    i = 131
    with open(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_{i}.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype(int)
    f1, micro, macro, weighted, rmse, balanced = print_data(y_test, y_pred, y_pred_classes)
    print('online performances')
    print(f'f1: {f1}')
    print(f'micro f1: {micro}')
    print(f'macro f1: {macro}')
    print(f'weighted f1: {weighted}')
    print(f'rmse: {rmse}')
    print(f'balanced: {balanced}')

def generate_test_card_online():

        embeddings_path = f'{path_root}/data/facts/aladdin/offline_embeddings.pkl'
        kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
        concatenated_embeddings, labels_data = transE(kg_path=kg_path, embeddings_path=embeddings_path)

        X, y = createDatasetTransE(concatenated_embeddings, labels_data)
        X_online, y_online, X, y, X_test, y_test = splitData(X, y, online=False, test=True)

        with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl', 'rb') as f:
            model = pickle.load(f)
        print("Model saved successfully.")

        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred > 0.5).astype(int)
        f1, micro, macro, weighted, rmse, balanced = print_data(y_test, y_pred, y_pred_classes)
        min_f1, min_micro, min_macro, min_weighted, min_rmse, min_balanced = f1, micro, macro, weighted, rmse, balanced
        for i in range(131, 132):

            if os.path.exists(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_{i}.pkl'):
                with open(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_{i}.pkl', 'rb') as f:
                    model = pickle.load(f)
                print("Model loaded successfully.")

                y_pred = model.predict(X_test)
                y_pred_classes = (y_pred > 0.5).astype(int)
                f1, micro, macro, weighted, rmse, balanced = print_data(y_test, y_pred, y_pred_classes)
                if balanced > min_balanced:
                    print('cur min balanced ', i)
                    min_balanced = balanced
                if micro > min_micro:
                    print('cur max balanced ', i)
                    min_micro = micro
                if weighted > min_weighted:
                    print('cur max weighted ', i)
                    min_weighted = weighted

                path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'
                embeddings_path = f'{path_root}/data/facts/aladdin/online_all_embeddings.pkl'
                concatenated_embeddings, _ = transE(kg_path=path_emb, embeddings_path=embeddings_path, labels=False)
                run_path = f'{path_root}/data/facts/aladdin/online_runs/all_runs.run'
                run = readRunFactForCards(run_path)

                original = generate_cards_online(model=model, test_queries=[], run=run,
                                                                     concatenated_embeddings=concatenated_embeddings)

                original_path = f'{path_root}/data/facts/replaced_00_online.csv'
                original.to_csv(original_path, index=False)


def generate_test_cards():

    embeddings_path = f'{path_root}/data/facts/offline_embeddings.pkl'
    kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
    concatenated_embeddings, labels_data = transE(kg_path=kg_path,embeddings_path=embeddings_path)

    X, y = createDatasetTransE(concatenated_embeddings, labels_data)
    X_online,y_online,X,y,X_test,y_test = splitData(X, y, online=False,test=True)

    with open(f'{path_root}/data/facts/sgd_regressor_model_offline.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model saved successfully.")


    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype(int)
    f1,micro,macro,weighted,rmse,balanced = print_data(y_test,y_pred, y_pred_classes)
    min_f1, min_micro, min_macro, min_weighted, min_rmse, min_balanced = f1,micro,macro,weighted,rmse,balanced
    for i in range(131,132):

        if os.path.exists(f'{path_root}/data/facts/models1/sgd_regressor_model_online_iter_{i}.pkl'):
            with open(f'{path_root}/data/facts/models1/sgd_regressor_model_online_iter_{i}.pkl', 'rb') as f:
                model = pickle.load(f)
            print("Model loaded successfully.")


            y_pred = model.predict(X_test)
            y_pred_classes = (y_pred > 0.5).astype(int)
            f1,micro,macro,weighted,rmse,balanced = print_data(y_test,y_pred, y_pred_classes)
            if balanced > min_balanced:
                print('cur min balanced ',i)
                min_balanced = balanced
            if micro > min_micro:
                print('cur max balanced ',i)
                min_micro = micro
            if weighted > min_weighted:
                print('cur max weighted ',i)
                min_weighted = weighted

            path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'
            embeddings_path = f'{path_root}/data/facts/online_all_embeddings.pkl'
            concatenated_embeddings, _ = transE(kg_path=path_emb, embeddings_path=embeddings_path, labels=False)
            run_path = f'{path_root}/data/facts/original/all_runs.run'
            run = readRunFactForCards(run_path)

            original, replaced, invalid_queries = generate_cards(model=model, test_queries=[], run=run,
                                                                 concatenated_embeddings=concatenated_embeddings)

            original_qids_tups = original[['qid','model']].drop_duplicates().values
            original_qids_tups_list = [tuple(row) for row in original_qids_tups]

            session_path = f'{path_root}/data/facts/sessions1/session_state_{i}.pkl'
            logs = pickle.load(open(session_path, 'rb'))
            qids = logs['seen_qid_mod']



            original_qids_test = [q for q in original_qids_tups_list if q not in qids]
            qids_original = list(set([q[0] for q in original_qids_test]))


            sampled = random.sample(qids_original, 80)
            test_set_q = []
            test_set_m = []
            tups = []

            to_exclude = []
            #for tup in tups:
            r = replaced.groupby(['qid', 'model'], group_keys=False).filter(should_keep)
            v = r[['qid','model']].drop_duplicates().values
            v = [tuple(x) for x in v]
            to_exclude.extend(v)


            for q in sampled:
                found = False
                c = 0
                while not found and c < 10:
                    c+=1
                    model = random.sample(['relin', 'ranking_imp_t100_d2_cv', 'ranking_utility_t100_d3_cv', 'ranking_rel_t100_d2_cv'],1)[0]
                    if tuple([q,model]) in original_qids_test and tuple([q,model]) not in to_exclude:
                        test_set_q.append(q)
                        test_set_m.append(model)
                        tups.append(tuple([q,model]))
                        found = True


            print(f'cur_i {i}')
            print('\n\n')
            if len(test_set_q) >= 50:
                print(len(test_set_q))
                print(len(tups))
                original = original[original[['qid', 'model']].apply(tuple, axis=1).isin(tups)]
                print(len(original['qid'].unique().tolist()))
                replaced = replaced[replaced[['qid', 'model']].apply(tuple, axis=1).isin(tups)]
                print(len(original['qid'].unique().tolist()))

                qids_test = pd.read_csv( f'{path_root}/data/facts/original_00.csv')
                qids_test = qids_test[['qid', 'model']].drop_duplicates().values
                qids_test = [tuple(v) for v in qids_test]
                replaced_tups = replaced[['qid','model']].drop_duplicates().values
                for p in qids_test:
                    if tuple(p) not in replaced_tups:
                        print('ATTENTION')
                print()
            #     print(len(original[['qid', 'model']].drop_duplicates()))
            #     original_path = f'{path_root}/data/facts/original_1.csv'
            #     replaced_path = f'{path_root}/data/facts/replaced_1.csv'
            #     replaced.to_csv(replaced_path, index=False)
            #     original.to_csv(original_path, index=False)

def entity_summarization():

    """This method computes the runs for the entity summarization task"""

    with open(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_131.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")

    path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'
    embeddings_path = f'{path_root}/data/facts/online_all_embeddings.pkl'
    concatenated_embeddings, _ = transE(kg_path=path_emb, embeddings_path=embeddings_path, labels=False)
    run_path = f'{path_root}/data/facts/original/all_runs.run'
    relin_path = f'{path_root}/data/facts/online_runs/relin_rerank.run'
    imp_path = f'{path_root}/data/facts/online_runs/dynes_imp_rerank.run'
    rel_path = f'{path_root}/data/facts/online_runs/dynes_rel_rerank.run'
    utility_path = f'{path_root}/data/facts/online_runs/dynes_utility_rerank.run'
    run = readRunFact(run_path)
    X, _ = createDatasetTransE(concatenated_embeddings, None)
    y_pred = model.predict(X)
    for emb,y in zip(concatenated_embeddings, y_pred):
        emb['prediction'] = y
    embedding_df = pd.DataFrame(concatenated_embeddings)
    print(run.columns)
    run = run.rename(columns={'fact_id': 'id', 'query': 'qid'})

    run["id"] = run["id"].astype(str)
    embedding_df["id"] = embedding_df["id"].astype(str)
    run = run.merge(embedding_df, on=['id'], how='left')
    run = run[run['score'] != 'score']
    run.dropna(subset=['score'])
    run['score'] = run['score'].astype(float)
    run['score_mm'] = run.groupby(['qid','model'])['score'].transform(lambda x: (x - x.min()) / (x.max() - x.min()))
    run['prediction'] = run['prediction'].clip(lower=0, upper=1)
    run['score_total'] = run['score_mm'] + run['prediction']
    run = run.groupby(['qid','model']).apply(lambda group: group.sort_values(by='score_total', ascending=False))
    # reset the index after sorting
    run.reset_index(drop=True, inplace=True)
    # reset the ranking order
    run.loc[:, 'rank_q'] = run.groupby(['qid','model']).cumcount() + 1
    run = run.drop(columns=['subject', 'predicate','rank','score', 'object','triple_embedding','prediction','score_mm'])

    run_relin = run[run['model'] == 'relin']

    run_relin = run_relin[['qid','entity','id','rank_q','score_total','model']]

    run_relin.to_csv(relin_path, index=False, sep='\t',header=False)
    run_utility = run[run['model'] == 'ranking_utility_t100_d3_cv']
    run_utility = run_utility[['qid','entity','id','rank_q','score_total','model']]

    run_utility.to_csv(utility_path, index=False, sep='\t',header=False)
    run_imp = run[run['model'] == 'ranking_imp_t100_d2_cv']
    run_imp = run_imp[['qid','entity','id','rank_q','score_total','model']]

    run_imp.to_csv(imp_path, index=False, sep='\t',header=False)
    run_rel = run[run['model'] == 'ranking_rel_t100_d2_cv']
    run_rel = run_rel[['qid','entity','id','rank_q','score_total','model']]
    run_rel.to_csv(rel_path, index=False, sep='\t',header=False)


def generate_replaced_runs(cutoff = 5):
    with open(f'{path_root}/data/facts/models1/sgd_regressor_model_online_iter_131.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")

    path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'
    embeddings_path = f'{path_root}/data/facts/online_all_embeddings.pkl'
    concatenated_embeddings, _ = transE(kg_path=path_emb, embeddings_path=embeddings_path, labels=False)
    run_path = f'{path_root}/data/facts/original/all_runs.run'
    relin_path = f'{path_root}/data/facts/replaced_runs_{cutoff}/relin_rerank.run'
    imp_path = f'{path_root}/data/facts/replaced_runs_{cutoff}/dynes_imp_rerank.run'
    rel_path = f'{path_root}/data/facts/replaced_runs_{cutoff}/dynes_rel_rerank.run'
    utility_path = f'{path_root}/data/facts/replaced_runs_{cutoff}/dynes_utility_rerank.run'
    run = readRunFactForCards(run_path)
    X, _ = createDatasetTransE(concatenated_embeddings, None)
    y_pred = model.predict(X)
    for emb,y in zip(concatenated_embeddings, y_pred):
        emb['prediction'] = y

    original, run, invalid_queries = generate_cards(model=model, test_queries=[], run=run,
                                                         concatenated_embeddings=concatenated_embeddings,cutoff=cutoff,replaced_runs=True)
    run['rank'] = run['rank'].astype(int)
    run = (
        run
        .groupby(['qid', 'model'], group_keys=False)
        .apply(lambda x: x.sort_values('rank'))
    )
    run = run[['qid','entity','id','rank','score','model']]

    run_relin = run[run['model'] == 'relin']
    run_relin.to_csv(relin_path, index=False, sep='\t',header=False)
    run_utility = run[run['model'] == 'ranking_utility_t100_d3_cv']
    run_utility.to_csv(utility_path, index=False, sep='\t',header=False)
    run_imp = run[run['model'] == 'ranking_imp_t100_d2_cv']
    run_imp.to_csv(imp_path, index=False, sep='\t',header=False)
    run_rel = run[run['model'] == 'ranking_rel_t100_d2_cv']
    run_rel.to_csv(rel_path, index=False, sep='\t',header=False)


def readRunFactForCards(file):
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
        df = pd.read_csv(file, sep='\t', names=['query','entity','fact_id', 'rank', 'score', 'model','id','qid','qtext','subj','pred','obj','imp','rel','utility','quality','stratum','quality_total','rank_q'])
    else:
        df = pd.read_csv(file, sep='\t', names=['query','entity','fact_id', 'rank', 'score', 'model'])
    has_none = df.isnull().values.any()
    if has_none:
        df = pd.read_csv(file, sep=' ', names=['query','entity','fact_id', 'rank', 'score', 'model'])

    return df


def _ktau_union(orig_run, rep_run, avoidQ, trim_thresh=10, pbar=False):  # taken and modified from https://github.com/irgroup/repro_eval/blob/master/repro_eval/measure/document_order.py
    """
    Helping function returning a generator to determine Kendall's tau Union (KTU) for all topics.

    @param orig_run: The original run.
    @param rep_run: The reproduced/replicated run.
    @param avoidQ: The set of queries to avoid considering
    @param trim_thresh: Threshold values for the number of documents to be compared.
    @param pbar: Boolean value indicating if progress bar should be printed.
    @return: Generator with KTU values.
    """

    generator = tqdm(rep_run.items()) if pbar else rep_run.items()

    for topic, docs in generator:
        if topic in avoidQ:
            continue

        min_len = min(len(list(orig_run.get(topic).keys())),len(list(rep_run.get(topic).keys())))
        orig_docs = list(orig_run.get(topic).keys())[:min_len][:trim_thresh]
        rep_docs = list(rep_run.get(topic).keys())[:min_len][:trim_thresh]
        union = list(sorted(set(orig_docs + rep_docs)))
        orig_idx = [union.index(doc) for doc in orig_docs]
        rep_idx = [union.index(doc) for doc in rep_docs]
        yield topic, round(kendalltau(orig_idx, rep_idx).correlation, 14)


def ktau_union(orig_run, rep_run, avoidQ, trim_thresh=10, pbar=False):  # taken and modified from https://github.com/irgroup/repro_eval/blob/master/repro_eval/measure/document_order.py
    """
    Determines the Kendall's tau Union (KTU) between the original and reproduced document orderings
    according to the following paper:
    Timo Breuer, Nicola Ferro, Norbert Fuhr, Maria Maistro, Tetsuya Sakai, Philipp Schaer, Ian Soboroff.
    How to Measure the Reproducibility of System-oriented IR Experiments.
    Proceedings of SIGIR, pages 349-358, 2020.

    @param orig_run: The original run.
    @param rep_run: The reproduced/replicated run.
    @param avoidQ: The set of queries to avoid considering
    @param trim_thresh: Threshold values for the number of documents to be compared.
    @param pbar: Boolean value indicating if progress bar should be printed.
    @return: Dictionary with KTU values that compare the document orderings of the original and reproduced runs.
    """

    return dict(_ktau_union(orig_run, rep_run, avoidQ, trim_thresh=trim_thresh, pbar=pbar))


def KTau_analysis():

    """KTAU and tauAP"""

    method = []
    all_5, all_10 = 0,0
    pathdir = './data/facts/online_runs/'
    for filename in os.listdir(pathdir):
        runfile = f'./data/facts/online_runs/{filename}'
        runrfile = f'./data/facts/original/{filename.replace("_rerank","")}'
        if 'all' not in filename and '.DS_Store' not in filename:

            #run = readRun(f'{file_path}_rerank.run')
            run = readRunFact(runrfile)
            rrun = readRunFact(runfile)


            q2run = run.groupby('query')[['fact_id','score']].apply(lambda x: dict(x[['fact_id','score']].to_records(index=False)))
            q2rrun = rrun.groupby('query')[['fact_id','score']].apply(lambda x: dict(x[['fact_id', 'score']].to_records(index=False)))

            # compute KTU
            kTaus = ktau_union(q2run, q2rrun, [], trim_thresh=5)
            all_5 += round(sum(kTaus.values())/len(kTaus), 4)
            print(f'KTU={round(sum(kTaus.values())/len(kTaus), 4)} between {runrfile} and its online at cutoff={5}')
            kTaus = ktau_union(q2run, q2rrun, [], trim_thresh=10)
            all_10 += round(sum(kTaus.values())/len(kTaus), 4)
            print(f'KTU={round(sum(kTaus.values())/len(kTaus), 4)} between {runrfile} and its online at cutoff={10}')


def ttest(runtype='rerank',qrels=None,run_original=None,run_rerank=None):
    print('ttest at cutoff 10')
    # if os.path.exists('/ssd/data/irrera/entity_cards/data/analysis/ndcg0.json'):
    #     ndcg_obj = json.load(open('/ssd/data/irrera/entity_cards/data/facts/analysis/ndcg0.json','r'))
    #     filtered_5,filtered_10, filtered_100 = ndcg_obj['filtered_5'],ndcg_obj['filtered_10'], ndcg_obj['filtered_100']
    #     final_5,final_10, final_100 = ndcg_obj['final_5'],ndcg_obj['final_10'], ndcg_obj['final_100']
    # else:
    filtered_5,filtered_10,filtered_100 = getnDCGPerQuery('original',qrels,run_original)
    final_5,final_10,final_100 = getnDCGPerQuery(runtype,qrels,run_rerank)

        # json_obj = {'filtered_5':filtered_5,'final_5':final_5,'filtered_10':filtered_10,'final_10':final_10,'filtered_100':filtered_100,'final_100':final_100}
        # json.dump(json_obj,open('/ssd/data/irrera/entity_cards/data/facts/analysis/ndcg0.json','w'))

    for key in list(final_10.keys()):
        print('model: ',key)

        filtered_vals_5,filtered_vals_10, filtered_vals_100 = [],[],[]
        final_vals_5,final_vals_10, final_vals_100 = [],[],[]
        for q in list(filtered_10[key].keys()):
            filtered_vals_5.append(filtered_5[key][q])
            filtered_vals_10.append(filtered_10[key][q])
            filtered_vals_100.append(filtered_100[key][q])
            final_vals_5.append(final_5[key][q])
            final_vals_10.append(final_10[key][q])
            final_vals_100.append(final_100[key][q])
        print('cutoff 5')
        t_stat, p_value = ttest_rel(filtered_vals_5, final_vals_5)
        print(t_stat,p_value)
        print('cutoff 10')
        t_stat, p_value = ttest_rel(filtered_vals_10, final_vals_10)
        print(t_stat,p_value)
        print('cutoff 100: ')
        t_stat, p_value = ttest_rel(filtered_vals_100, final_vals_100)
        print(t_stat,p_value)



def concat_runs():

    # create a unique single run from the four selected

    run_path = f'{path_root}/data/facts/online_runs/all_runs.run'
    run_all = None
    for rp in os.listdir(f'{path_root}/data/facts/online_runs/'):
        rp = f'{path_root}/data/facts/online_runs/' + rp
        run = readRunFact(rp)
        if run_all is None:
            run_all = run
        else:
            run_all = pd.concat([run_all, run])
    run_all.to_csv(run_path, index=False, sep='\t')

import matplotlib.pyplot as plt




def defect_recommendation(strata = None):

    # get the test set
    if strata:
        strataData = json.load(open(f'{path_root}/data/facts/strata/kg.json'))
        for k,v in strataData.items():
            strata_vals = [tuple(triple[0]) for triple in v]
            strataData[k] = strata_vals

    embeddings_path = f'{path_root}/data/facts/aladdin/offline_embeddings.pkl'
    kg_path = f'{path_root}/data/DBPEDIA/data/kg.json'
    concatenated_embeddings, labels_data = transE(kg_path=kg_path,embeddings_path=embeddings_path)

    X, y = createDatasetTransE(concatenated_embeddings, labels_data)
    X_online,y_online,X,y,X_test,y_test = splitData(X, y, online=False,test=True)
    if strata:
        facts_indices = []
        facts_ids = []
        test_trip = []
        triples = [t['triple_embedding'] for t in concatenated_embeddings]
        for x,y in zip(X_test,y_test):
            for idx, t in enumerate(triples):
                if np.array_equal(x, t):
                    obj = concatenated_embeddings[idx]
                    obj['concat'] = tuple([concatenated_embeddings[idx]['subject'],concatenated_embeddings[idx]['predicate'],concatenated_embeddings[idx]['object']])
                    obj['label'] = y
                    test_trip.append(obj)
                    break


        strato_0 = strataData['0']
        strato_7 = strataData['6'] + strataData['5'] + strataData['4']
        X_test_f = []
        y_test_f = []
        for test_fact in test_trip:
            if test_fact['concat'] in strato_0 and strata == 'low':
                X_test_f.append(test_fact['triple_embedding'])
                y_test_f.append(test_fact['label'])
            if test_fact['concat'] in strato_7 and strata == 'high':
                X_test_f.append(test_fact['triple_embedding'])
                y_test_f.append(test_fact['label'])

        print('strata with len ',{len(y_test_f)})


        X_test = np.array(X_test_f)
        y_test = np.array(y_test_f)
    print('saving model')
    with open(f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model saved successfully.")
    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype(int)

    print_data(y_test,y_pred, y_pred_classes)

    sorted_indices = np.argsort(y_pred)

    # Sort both arrays using these indices
    y_test_s = y_test[sorted_indices]
    y_pred_s = y_pred[sorted_indices]
    y_pred_classes_s = y_pred_classes[sorted_indices]

    y_test_sf_offline = 1 - y_test_s
    y_pred_classes_sf_offline = 1 - y_pred_classes_s
    y_pred_s_offline = 1 - y_pred_s


    with open(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_131.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model saved successfully.")
    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype(int)

    print_data(y_test,y_pred, y_pred_classes)

    sorted_indices = np.argsort(y_pred)

    # Sort both arrays using these indices
    y_test_s = y_test[sorted_indices]
    y_pred_s = y_pred[sorted_indices]
    y_pred_classes_s = y_pred_classes[sorted_indices]
    y_test_sf = 1 - y_test_s
    y_pred_classes_sf = 1 - y_pred_classes_s
    y_pred_s = 1 - y_pred_s
    precision, recall, thresholds = precision_recall_curve(y_test_sf[5:500], y_pred_s[5:500])
    for i in [100,200,250,500]:

        print(f'precision at {i}')
        p_off = round(precision_score(y_test_sf_offline[:i], y_pred_classes_sf_offline[:i],average='weighted'),3)
        r_off = round(recall_score(y_test_sf_offline[:i], y_pred_classes_sf_offline[:i],average='weighted'),3)
        p = round(precision_score(y_test_sf[:i], y_pred_classes_sf[:i],average='weighted'),3)
        r = round(recall_score(y_test_sf[:i], y_pred_classes_sf[:i],average='weighted'),3)

        print('results offline vs online')
        print(p,p_off)
        print(r,r_off)
        print(f'precision offline: {p_off}\n recall offline: {r_off}\n precision online: {p} \n recall online:{r}')
        print('\n\n')



def entity_card_generation_majority_vote():
    queries = {}
    for file in os.listdir(f'{path_root}/data/answers/'):
        if 'online' in file and 'MarcoMart' not in file and 'answers.' not in file:
            data = json.load(open(f'{path_root}/data/answers/' + file, 'r'))
            for k in data.keys():
                if k not in queries:
                    queries[k] = [data[k]]
                else:
                    queries[k].append(data[k])
    majority={}
    for k,v in queries.items():
        conteggio = Counter(v)
        massimo = max(conteggio.values())

        # Trova tutti gli elementi con frequenza massima
        maggioritari = [elem for elem, count in conteggio.items() if count == massimo]

        # In caso di pareggio, preferisci 'B' o 'C' se presenti
        for preferito in ['B', 'C']:
            if preferito in maggioritari and preferito == 'B':
                vincitore = preferito
                break
            elif  preferito in maggioritari and preferito == 'C':
                vincitore = preferito
                break
        else:
            vincitore = maggioritari[0]  # Se né 'B' né 'C' sono presenti, prendi il primo qualsiasi

        print(f"Vincitore {k}: {vincitore}")
        majority[k] = vincitore
    json.dump(majority, open(f'{path_root}/data/answers/majorityOnline.json', 'w'),indent=4)
    print()


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Specify the task to execute.")

    # Aggiungi l'argomento --task
    parser.add_argument(
        '--task',
        type=str,
        required=True,
        choices=[
            'card_generation',
            'entity_summarization',
            'defect_recommendation',
            'defect_detection'
        ],
        help="Specify the task to execute."
    )

    if parser.parse_args().task == 'card_generation':
        entity_card_generation_majority_vote()

    elif parser.parse_args().task == 'entity_summarization':
        entity_summarization()
        qrels = './data/facts/qrels/qrels-rel.txt'
        run = './data/facts'
        runr = './data/facts'

        # compute kendall tau analysis
        KTau_analysis()
        # compute ttest tau analysis
        ttest('online_runs', qrels, run_original=run, run_rerank=runr)
        # compute coehns' d
        compute_coehns_d('online_runs', qrels, run_original=run, run_rerank=runr)
    elif parser.parse_args().task == 'defect_recommendation':
        defect_recommendation(strata=None)
    elif parser.parse_args().task == 'defect_detection':
        defect_detection()

