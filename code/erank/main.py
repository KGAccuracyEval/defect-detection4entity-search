import argparse
import pandas as pd
import json

from glob import glob

parser = argparse.ArgumentParser()
parser.add_argument('--method', default='bm25-ca_v2', choices=['dynes_utility', 'relin'], help='Target method.')
args = parser.parse_args()
import os
import csv
import json

from SPARQLWrapper import SPARQLWrapper, JSON

import multiprocessing
path_root = '.'
#strato = pd.read_csv(f'{path_root}/data/entities/entitySizes_stratum0.csv',index_col='entity')
weights = [0.83, 0.85, 0.85, 0.89, 0.89, 0.90, 0.87]
weights_sum = [0.0, 0.53, 0.77, 0.92, 0.97, 0.97, 0.99]





def check_redir_list(entities):
    # Imposta l'endpoint SPARQL
    endpoint = 'http://localhost:8890/sparql'
    sparql = SPARQLWrapper(endpoint)

    # Costruisce la parte VALUES per gestire più entità
    entities_sparql = " ".join(f"dbr:{e}" for e in entities)

    # Query SPARQL per ottenere i redirect
    query = f"""
    PREFIX dbr: <http://dbpedia.org/resource/>
    PREFIX dbo: <http://dbpedia.org/ontology/>

    SELECT ?s ?o WHERE {{
        VALUES ?s {{ {entities_sparql} }}
        ?s dbo:wikiPageRedirects ?o.
    }}
    """

    # Imposta valori iniziali per paginazione
    offset = 0
    limit = 10000
    nextBatch = True
    redirects = set()

    while nextBatch:
        # Costruisce la query con paginazione
        paginationData = f'\nOFFSET {offset}\nLIMIT {limit}'
        sparql.setQuery(query + paginationData)
        sparql.setReturnFormat(JSON)

        try:
            results = sparql.query().convert()
        except Exception as e:
            print(query + paginationData)
            return [],[]

        # Elabora i risultati
        fetchedRedirects = results['results']['bindings']
        redirects.update([(r['s']['value'], r['o']['value']) for r in fetchedRedirects])

        if len(fetchedRedirects) < limit:
            nextBatch = False
        else:
            offset += limit

    redirects = list(redirects)
    redirects = [x.replace('http://dbpedia.org/resource/', '').replace('http://dbpedia.org/ontology/', '') for x
           in redirects]
    redir,not_redir = [],[]
    redir = [e for e in redirects if e in entities]
    not_redir = [e for e in redirects if e not in entities]
    return list(redir),list(not_redir)


def check_cateogry_list(entities):
    # Imposta l'endpoint SPARQL
    endpoint = 'http://localhost:8890/sparql'
    sparql = SPARQLWrapper(endpoint)

    # Costruisce la parte VALUES per gestire più entità
    entities_sparql = " ".join(f"dbr:{e}" for e in entities)

    # Query SPARQL per ottenere i redirect
    query = f"""
        PREFIX dbr: <http://dbpedia.org/resource/>
        PREFIX dct: <http://purl.org/dc/terms/>

        SELECT ?s ?o WHERE {{
            ?s dct:subject ?category .
            VALUES ?category {{ {entities} }}
        }}
        """

    # Imposta valori iniziali per paginazione
    offset = 0
    limit = 10000
    nextBatch = True
    redirects = set()

    while nextBatch:
        # Costruisce la query con paginazione
        paginationData = f'\nOFFSET {offset}\nLIMIT {limit}'
        sparql.setQuery(query + paginationData)
        sparql.setReturnFormat(JSON)

        try:
            results = sparql.query().convert()
        except Exception as e:
            print(query + paginationData)
            raise Exception(e)

        # Elabora i risultati
        fetchedRedirects = results['results']['bindings']
        redirects.update([(r['s']['value'], r['o']['value']) for r in fetchedRedirects])

        if len(fetchedRedirects) < limit:
            nextBatch = False
        else:
            offset += limit

    redirects = list(redirects)
    redirects = [x.replace('http://dbpedia.org/resource/', '').replace('http://dbpedia.org/ontology/', '') for x
                 in redirects]
    redir, not_redir = [], []
    redir = [e for e in redirects if e in entities]
    not_redir = [e for e in redirects if e not in entities]
    return list(redir), list(not_redir)



def check_redir(entity):
    # set the endpoint URL

    endpoint = 'http://localhost:8890/sparql'
    # connect to SPARQL URL
    sparql = SPARQLWrapper(endpoint)

    query = f"PREFIX dbr:<http://dbpedia.org/resource/> SELECT ?o WHERE {{<http://dbpedia.org/resource/{entity}> <http://dbpedia.org/ontology/wikiPageRedirects> ?o}}"
    #print(query)


    endpoint = 'http://localhost:8890/sparql'
    # connect to SPARQL URL
    sparql = SPARQLWrapper(endpoint)

    # set the query to fetch DBpedia facts and propagate it len(entities) times

    # set init values for offset and limit
    offset = 0
    limit = 10000

    # flag to indicate if there are more results
    nextBatch = True

    entities = set()
    while nextBatch:  # continue to fetch query results until nextBatch is False
        # set pagination text to be appended to query
        paginationData = '\nOFFSET {}\nLIMIT {}'
        # set the SPARQL query with current offset and limit
        sparql.setQuery(query + paginationData.format(offset, limit))
        # set the return format to JSON
        sparql.setReturnFormat(JSON)

        try:
            # execute query and fetch results
            results = sparql.query().convert()
        except Exception as e:
            print(query + paginationData.format(offset, limit))
            print(e)
            return []

        # process the results
        fetchedEntities = results['results']['bindings']
        entities.update([r['o']['value'] for r in fetchedEntities])
        #facts.update([(ent, fFact['p']['value'], fFact['o']['value']) for fFact in fetchedFacts])

        if len(fetchedEntities) < limit:  # no more results
            nextBatch = False
        else:  # more results -- update offset
            offset += limit

    #print(list(entities))
    # return fetched facts
    return list(entities)

def check_category(entity):
    # set the endpoint URL

    endpoint = 'http://localhost:8890/sparql'
    # connect to SPARQL URL

    query = (f"PREFIX dbr:<http://dbpedia.org/resource/> SELECT ?s WHERE {{?s <http://purl.org/dc/terms/subject> <http://dbpedia.org/resource/{entity}>}}")
    #print(query)


    endpoint = 'http://localhost:8890/sparql'
    # connect to SPARQL URL
    sparql = SPARQLWrapper(endpoint)

    # set the query to fetch DBpedia facts and propagate it len(entities) times

    # set init values for offset and limit
    offset = 0
    limit = 10000

    # flag to indicate if there are more results
    nextBatch = True

    entities = set()
    while nextBatch:  # continue to fetch query results until nextBatch is False
        # set pagination text to be appended to query
        paginationData = '\nOFFSET {}\nLIMIT {}'
        # set the SPARQL query with current offset and limit
        sparql.setQuery(query + paginationData.format(offset, limit))
        # set the return format to JSON
        sparql.setReturnFormat(JSON)

        try:
            # execute query and fetch results
            results = sparql.query().convert()
        except Exception as e:
            print(query + paginationData.format(offset, limit))
            print(e)
            return []

        # process the results
        fetchedEntities = results['results']['bindings']
        entities.update([r['s']['value'] for r in fetchedEntities])
        #facts.update([(ent, fFact['p']['value'], fFact['o']['value']) for fFact in fetchedFacts])

        if len(fetchedEntities) < limit:  # no more results
            nextBatch = False
        else:  # more results -- update offset
            offset += limit

    # return fetched facts
    return list(entities)


def redirNotFoundProcessing(entities):
    entities = [entity.replace('>','').replace('<dbpedia:','') for entity in entities]
    entities_found, entities_not_found = check_redir_list(entities)



def notFoundProcessing(entity):
    entity = entity.replace('>','').replace('<dbpedia:','')
    count = 0
    val = None
    if entity in strato.index.tolist():

        count = 3

    if count == 0:
        ent = check_redir(entity)
        if "Category" in entity:
            ent = check_category(entity)

        ent = [x.replace('http://dbpedia.org/resource/', '').replace('http://dbpedia.org/ontology/', '') for x
                        in ent]

        if ent == []:
            #print('not found in redir e category')
            val = -2
        else:
            t = 0
            if len(list(set(ent).intersection(strato.index.tolist()))) > 0:
                t = 1

            if t == 0:
                #print('not found for avg')
                val = -1 # nessuna entità tra cui fare media
            else:
                #print('found with avg')
                val =  1 # compute avg weight

    return val

def compute_weight(e):
    """Funzione per calcolare il peso di un singolo elemento"""
    if e not in strato.index:
        return 0  # Se non è presente, restituisce 0
    row = strato.loc[e]
    w, c = 0, 0

    for i in range(7):
        w += row[f'count_{i + 1}'] * weights[i]
        c += row[f'count_{i + 1}']

    return w / c if c > 0 else 0

def getEntityWeight(entity):
    weights = [0.83, 0.85, 0.85, 0.89, 0.89, 0.90, 0.87]
    entity = str(entity).replace('>','').replace('<dbpedia:','')
    weight = 0
    count = 0
    if entity in strato.index.tolist():

        for i in range(7):
            weight += strato.loc[entity][f'count_{i+1}'] * weights[i]
            count += strato.loc[entity][f'count_{i+1}']

    if count == 0:
        if "Category" in entity:
            ent = check_category(entity)
        else:
            ent = check_redir(entity)

        ent = [x.replace('http://dbpedia.org/resource/', '').replace('http://dbpedia.org/ontology/', '') for x
                        in ent]

        if ent == []:
            return 0
        else:
            t = len(list(set(ent).intersection(strato.index.tolist())))
            print(f'{entity} length: {len(ent)}')
            #print(strato)
            df_f = strato.loc[strato.index.isin(ent)]
            df_f = df_f.copy()
            df_f['total_count'] = df_f.sum(axis=1)
            df_f = df_f.copy()
            df_f['total_weight'] = df_f.iloc[:,:-1].mul(weights, axis=1).sum(axis=1)
            df_f = df_f.copy()
            df_f['total'] = df_f['total_weight'] / df_f['total_count']

            weight_total = df_f['total'].sum()
            # with multiprocessing.Pool(processes=50) as pool:
            #     results = pool.map(compute_weight, ent)
            # weight_total = sum(results)

            # for e in ent:
            #     w,c = 0,0
            #     if e in strato.index.tolist():
            #         t+=1
            #         row = strato.loc[e]
            #
            #         for i in range(7):
            #             w += row[f'count_{i + 1}'] * weights[i]
            #             c += row[f'count_{i + 1}']
            #         weight_total += w/c
            if t > 0:
                return weight_total/t # compute avg weight
            return 0
    else:
        return weight/count



def readRunWithEstimate(file):
    """
    read run and convert into dataframe
    :param file: input run
    :return: run as pandas dataframe
    """

    fformat = file.split('.')[-1]

    if fformat != 'run':
        print('Format allowed is: run')
        raise Exception

    df = pd.read_csv(file, sep='\t', names=['query','Q0', 'entity', 'rank', 'score', 'model','entityEstimate','score_rerank','rank_q'])
    has_none = df.isnull().values.any()
    if has_none:
        df = pd.read_csv(file, sep=' ', names=['query','Q0', 'entity', 'rank', 'score', 'model','entityEstimate','score_rerank','rank_q'])

    return df

def readRun(file):
    """
    read run and convert into dataframe
    :param file: input run
    :return: run as pandas dataframe
    """

    fformat = file.split('.')[-1]
    print(fformat)
    print(file)
    if fformat != 'run':
        print('Format allowed is: run')
        raise Exception

    df = pd.read_csv(file, sep='\t', names=['query','Q0', 'entity', 'rank', 'score', 'model'])
    has_none = df.isnull().values.any()
    if has_none:
        df = pd.read_csv(file, sep=' ', names=['query', 'Q0', 'entity', 'rank', 'score', 'model'])

    return df



import multiprocessing as mp
def createRunQualityVRank():
    # read run
    print(os.getcwd())
    entity_json = {}
    entity_json = json.load(open(f"{path_root}/data/entities/entity_weights_v0.json", 'r'))



    for filename in os.listdir(f'{path_root}/data/entities/runs/original'):
        file_path = os.path.join(f'{path_root}/data/entities/runs/original/', filename)
        if os.path.isfile(file_path) and not '.DS' in file_path and not 'qrels' in file_path and not 'rerank.run' in file_path:
            run = readRun(file_path)
            print(file_path)
            print(run.shape)

            run['entityEstimate'] = run['entity'].map(lambda x: entity_json.get(x.replace('<dbpedia:','').replace('>','').replace('http://dbpedia.org/resource/',''), 0))
            r = run[run['entityEstimate'] == 0]
            print(r.shape)
            # perform min-max normalization over score
            run['score'] = run.groupby('query')['score'].transform(lambda x: (x - x.min()) / (x.max() - x.min()))
            # sum scores w/ accuracy estimates to perform re-ranking
            run['score_rerank'] = run['score'] + run['entityEstimate']

            # re-rank based on the updated score
            run = run.groupby('query').apply(lambda group: group.sort_values(by='score_rerank', ascending=False))
            # reset the index after sorting
            run.reset_index(drop=True, inplace=True)
            # reset the ranking order
            run.loc[:, 'rank_q'] = run.groupby('query').cumcount() + 1

            # drop accEstimate column
            #run = run.drop(['accEstimate'], axis=1)

            # store re-ranked run
            file_p = file_path.replace('/original/','/rerank/').replace('.run','_rerank.run')
            #run.to_csv(file_p, sep='\t',index=False,header=False)
            run = run.drop(['score'], axis=1)
            run = run.drop(['rank'], axis=1)
            run = run.drop(['entityEstimate'], axis=1)
            run = run.rename(columns={'rank_q': 'rank','score_rerank':'score'})
            run = run[['query', 'Q0', 'entity','rank','score','model']]
            #file_p = file_path.replace('/v0/','/v0_rerank/').replace('.run','_filtered_final.run')
            run.to_csv(file_p, sep='\t',index=False,header=False)






def countRelevantQrels():
    # open and read qrels
    qrels = open(f'{path_root}/data/qrels/qrels-v2.txt', 'r')
    qrels = pd.read_csv(qrels, sep='\t', names=['query', 'Q0', 'entity', 'qrel'])
    print(qrels.shape)
    qrels = qrels[qrels['qrel'] > 0]
    qrels = qrels.groupby('query').sum()
    mean_qrels = qrels['qrel'].mean(axis=0)
    std_qrels = qrels['qrel'].std(axis=0)
    print(mean_qrels)
    print(std_qrels)


def findRunEntities():
    entities = []
    for filename in os.listdir(f'{path_root}/data/runs/original/'):
        file_path = os.path.join(f'{path_root}/data/runs/original/', filename)
        if os.path.isfile(file_path)  and not 'rerank.run' in file_path and not 'qrels' in file_path:  # Check if it's a file
            print(f"Processing file: {file_path}")
            run = readRun(file_path)
            print(len(run['entity'].unique().tolist()))
            entities.extend(run['entity'].unique().tolist())


    entities = [str(e).replace('<dbpedia:','').replace('>','').replace('http://dbpedia.org/resource/','') for e in entities if e != numpy.nan]
    entities = list(set(entities))
    print(len(entities))

    json.dump(entities,open(f'{path_root}/data/entities/found_in_v0.json','w'))
    #return entities

def process_weight(entity):
   # print(f'processing entity: {entity}')
    e,val=0,0
    try:
        val = getEntityWeight(entity)
        return entity, val
    except Exception as err:
        print(entity)
        print(err)
        print(e,val)

def computeEntityWeights():
    entities = json.load(open(f'{path_root}/data/entities/found_in_v0.json','r'))
    print(len(entities))
    i = 0
    try:
        g = open(f'{path_root}/data/entities/entity_weights_v0.json', 'r')
        entities_weights = json.load(g)
    except Exception as err:
        entities_weights = {}

    print(f'ENTITIES: {len(list(entities_weights.keys()))}')
    j = 0
    entities = [e for e in entities if 'http://dbpedia.org/property/' not in e and not 'Category' in e]
    print(len(entities))
    if 'Category' in entities[0]:
        for e in entities:
            print('processing entity:', entities.index(e))
            e,val = process_weight(e)
            entities_weights[e] = val
            if entities.index(e) % 200 == 0:
                print(f'ENTITIES: {len(list(entities_weights.keys()))}')

                json.dump(entities_weights,
                          open(f'{path_root}/data/entities/entity_weights_v0.json', 'w'))

    else:
        while j < len(entities):
            j = i + 2000

            if j > len(entities):
                j = len(entities)
            print(f'Processing i: {i}, j: {j}')
            with mp.Pool(processes=mp.cpu_count()) as pool:
                results = pool.map(process_weight, entities[i:j])
            i += 2000
            for e, val in results:
                entities_weights[e] = val

            print(f'ENTITIES: {len(list(entities_weights.keys()))}')


            json.dump(entities_weights, open(f'{path_root}/data/entities/entity_weights_v0.json', 'w'))
    return entities_weights




if __name__ == "__main__":
    #findRunEntities()
    #computeEntityWeights()
    createRunQualityVRank()





