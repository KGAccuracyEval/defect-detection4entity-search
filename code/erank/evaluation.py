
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

import sys



def getnDCGPerQuery(runtype,qrels_file=None,run_path=None):

    run_path = f'{run_path}/{runtype}/'
    ndcg_obj_5 = {}
    ndcg_obj_10 = {}
    ndcg_obj_100 = {}
    for runf in os.listdir(run_path):
        run_file = os.path.join(run_path, runf)
        if (runtype == 'original' or '_final' in run_file or '_rerank' in run_file) and 'all' not in run_file and '.DS_Store' not in run_file:
            qrels = list(ir_measures.read_trec_qrels(qrels_file))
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
    final_5, final_10, final_100 = getnDCGPerQuery('rerank', qrels, run_rerank)
    for key in list(final_10.keys()):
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


def readRun(file):
    """
    read run and convert into dataframe
    :param file: input run
    :return: run as pandas dataframe
    """

    fformat = file.split('.')[-1]
    print(fformat)
    if fformat != 'run':
        print('Format allowed is: run')
        raise Exception

    if 'v2_rerank' in file:
        df = pd.read_csv(file, sep='\t', names=['query', 'Q0', 'entity', 'rank', 'score', 'model','quality','quality_total','rank_q'])
        return df

    df = pd.read_csv(file, sep='\t', names=['query','Q0', 'entity', 'rank', 'score', 'model'])
    has_none = df.isnull().values.any()
    if has_none:
        df = pd.read_csv(file, sep=' ', names=['query', 'Q0', 'entity', 'rank', 'score', 'model'])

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
    pathdir = f'{path_root}/data/entities/runs/rerank/'
    for filename in os.listdir(pathdir):
        runfile = f'{path_root}/data/entities/runs/rerank/{filename}'
        runrfile = f'{path_root}/data/entities/runs/original/{filename.replace("_rerank","")}'
        if 'all' not in filename and '.DS_Store' not in filename:
            print(runrfile)
            #run = readRun(f'{file_path}_rerank.run')
            run = readRun(runrfile)
            rrun = readRun(runfile)


            q2run = run.groupby('query')[['entity','score']].apply(lambda x: dict(x[['entity','score']].to_records(index=False)))
            q2rrun = rrun.groupby('query')[['entity','score']].apply(lambda x: dict(x[['entity', 'score']].to_records(index=False)))

            # compute KTU
            kTaus = ktau_union(q2run, q2rrun, [], trim_thresh=5)
            all_5 += round(sum(kTaus.values())/len(kTaus), 4)
            print(f'KTU={round(sum(kTaus.values())/len(kTaus), 4)} between {runrfile} and its online at cutoff={5}')
            kTaus = ktau_union(q2run, q2rrun, [], trim_thresh=10)
            all_10 += round(sum(kTaus.values())/len(kTaus), 4)
            print(f'KTU={round(sum(kTaus.values())/len(kTaus), 4)} between {runrfile} and its online at cutoff={10}')


def ttest(runtype='rerank',qrels=None,run_original=None,run_rerank=None):
    print('ttest at cutoff 10')
 
    filtered_5,filtered_10,filtered_100 = getnDCGPerQuery('original',qrels,run_original)
    final_5,final_10,final_100 = getnDCGPerQuery(runtype,qrels,run_rerank)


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




if __name__ == '__main__':


    qrels = './data/entities/runs/qrels-v2.txt'
    run = './data/entities/runs'
    runr = './data/entities/runs'
    KTau_analysis()

    #
    compute_coehns_d('rerank',qrels,run_original=run,run_rerank=runr)
    ttest('rerank',qrels,run_original=run,run_rerank=runr)
