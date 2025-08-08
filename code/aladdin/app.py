import json
import pickle

import streamlit as st
import random
import sys
import numpy as np
import os
import torch
torch.classes.__path__ = [os.path.join(torch.__path__[0], torch.classes.__file__)]
random_stat = 42
random.seed(random_stat)         # Python's built-in random
np.random.seed(random_stat)



# Aggiunge la directory principale al path
sys.path.append('.')

from aladdin import random_pick_test_set, path_root, readRunFact, transE, prettify_cards, generate_cards, onlineTraining
test_set, training_set = random_pick_test_set(size_test=20)
# transE sui facts
path_emb = f'{path_root}/data/DBPEDIA/data/fact_coll_triples.json'

folder_path =  f'{path_root}/data/facts/aladdin/models1/'

# carico l'ultimo modello salvato online. se non ce ne sono carico quello offline
files = [
    os.path.join(folder_path, f)
    for f in os.listdir(folder_path)
    if os.path.isfile(os.path.join(folder_path, f)) and f.endswith('.pkl') and 'model_online_' in f
]
if len(files) == 0:
    model_path = f'{path_root}/data/facts/aladdin/sgd_regressor_model_offline.pkl'
    st.session_state.iter = '1'
    session_path = f'{path_root}/data/facts/aladdin/sessions1/session_state_{st.session_state.iter}.pkl'

else:
    files.sort(key=lambda x: os.path.getmtime(x))
    # Prende il file più recente
    model_path = files[-1]
    st.session_state.iter = int(model_path.split('_iter_')[-1].split('.')[0])
    st.session_state.iter = str(st.session_state.iter)
    session_path = f'{path_root}/data/facts/aladdin/sessions/session_state_{st.session_state.iter}.pkl'

embeddings_path = f'{path_root}/data/facts/online_all_embeddings.pkl'
run_path = f'{path_root}/data/facts/original/all_runs.run'
run = readRunFact(run_path)
if 'seen_qid_mod' not in st.session_state: # list of tuples query, model to collect what I already saw
    st.session_state.seen_qid_mod = []
#print('seen_qid_mod',st.session_state.seen_qid_mod)
st.set_page_config(page_title=f"Entity cards", layout="wide")


def update_model(model,user_choices,card_original,card_replaced):
    print(user_choices)
    #indices = card_replaced[card_replaced['replaced'] == True]['rank'].tolist()
    ones = []
    zeros = []
    idx = 0
    for k,v in user_choices.items():

        if f'feedback_{idx}' == k:
            user_choice = v
            i = idx
            if user_choice == 'No':
                ones.append(card_original.iloc[i]['triple_embedding'][0])
                zeros.append(card_replaced.iloc[i]['triple_embedding'][0])

            elif user_choice == 'Yes':
                zeros.append(card_original.iloc[i]['triple_embedding'][0])
                ones.append(card_replaced.iloc[i]['triple_embedding'][0])
            elif user_choice == 'Both correct':
                print('user selected C')
                ones.append(card_replaced.iloc[i]['triple_embedding'][0])
                ones.append(card_original.iloc[i]['triple_embedding'][0])

            elif user_choice == 'Both not correct':
                print('user selected D')
                zeros.append(card_replaced.iloc[i]['triple_embedding'][0])
                zeros.append(card_original.iloc[i]['triple_embedding'][0])
        elif f'feedback_lon_{idx}' == k:
            i = idx
            user_choice = v
            if user_choice == 'Yes':
                ones.append(card_original.iloc[i]['triple_embedding'][0])
            elif user_choice == 'No':
                zeros.append(card_original.iloc[i]['triple_embedding'][0])
        idx += 1
    print('online')

    X = np.array(ones + zeros)
    y = np.array([1] * len(ones) + [0] * len(zeros))
    shuffle_indices = np.random.permutation(len(X))
    X = X[shuffle_indices]
    y = y[shuffle_indices]
    st.session_state.X = X
    st.session_state.y = y
    model = onlineTraining(model, X, y, random_sample=False)
    print('saving model')
    print(st.session_state.seen_qid_mod)
    with open(f'{path_root}/data/facts/aladdin/models1/sgd_regressor_model_online_iter_{len(st.session_state.seen_qid_mod)}.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved successfully.")
    f.close()


    with open(f'{path_root}/data/facts/aladdin/sessions1/session_state_{len(st.session_state.seen_qid_mod)}.pkl', 'wb') as f:
        pickle.dump(dict(st.session_state), f)

    print(st.session_state.seen_qid_mod)
    print('session saved successfully')
    return model




def generate_lists(model_path):
    if 'model' not in st.session_state:
        model = pickle.load(open(model_path, 'rb'))
        st.session_state.model = model
    else:
        model = st.session_state.model
    concatenated_embeddings, _ = transE(kg_path=path_emb, embeddings_path=embeddings_path, labels=False)

    original, replaced, invalid_queries = generate_cards(model=model, test_queries=[], run=run,
                                                         concatenated_embeddings=concatenated_embeddings)
    #qid_model_counts = original.groupby('qid')['model'].nunique()

    # Filtra qid che appaiono in almeno 4 modelli
    # valid_qids = qid_model_counts[qid_model_counts >= 4].index.tolist()
    # valid_qids = list(set(valid_qids))
    # test_set, _ = random_pick_test_set(valid_qids)
    training_set = original[~original['qid'].isin(test_set)]['qid'].unique().tolist()
    print('len training',len(training_set))
    # keep standardinput open and perform online learning

    c = 0
    while True:
        quer = [x for x in training_set if x not in test_set]
        query_sel = random.choice(quer)

        model_sel = random.choice(
            ['relin', 'ranking_imp_t100_d2_cv', 'ranking_utility_t100_d3_cv', 'ranking_rel_t100_d2_cv'])
        print(model_sel)
        print(query_sel)
        print(st.session_state.seen_qid_mod)
        c+=1
        while tuple([query_sel, model_sel]) in st.session_state.seen_qid_mod:
            #print('test',quer)
            query_sel = np.random.choice(quer)
            print(quer.index(query_sel))
            model_sel = np.random.choice(
                ['relin', 'ranking_imp_t100_d2_cv', 'ranking_utility_t100_d3_cv', 'ranking_rel_t100_d2_cv'])
            # print(query_sel)
            # print(model_sel)

        if  tuple([query_sel, model_sel]) not in st.session_state.seen_qid_mod:

            # print(query_sel)
            # print(model_sel)

            card_original_0 = original[(original['qid'] == query_sel) & (original['model'] == model_sel)].sort_values(by='rank')
            card_replaced_0 = replaced[(replaced['qid'] == query_sel) & (replaced['model'] == model_sel)].sort_values(by='rank')
            card_original,card_replaced = [],[]

            for i, row in card_original_0.iterrows():
                card_original.append([row["predicate"], row["object"], row["prediction"]])

            for i, row in card_replaced_0.iterrows():
                card_replaced.append([row["predicate"], row["object"], row["prediction"]])


            entity = original[(original['qid'] == query_sel) & (original['model'] == model_sel)]["entity"].unique().tolist()
            print('entity',entity)
            if len(entity) > 0:

                st.session_state.seen_qid_mod.append(tuple([query_sel, model_sel]))
                #print('appendo: ',st.session_state.seen_qid_mod)
                st.session_state.query_sel = query_sel
                st.session_state.model_sel = model_sel
                entity = entity[0]
                #print('return!')
                return card_original, card_replaced, entity,card_original_0, card_replaced_0



def update_lists(button_pressed):
    if button_pressed == "Card A":
        st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(model_path)
    elif button_pressed == "Card B":
        st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity = generate_lists(model_path)
    elif button_pressed == "The Same":
        st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity = generate_lists(model_path)
    st.title(f"Entity: {st.session_state.entity} - ({len(st.session_state.seen_qid_mod)}/356)")
    # Ricarica la pagina per mostrare le nuove informazioni
    st.rerun()

# Inizializza sessione
if "lista_sx" not in st.session_state:
    logs = None
    try:
        logs = pickle.load(open(session_path, 'rb'))
        st.session_state.seen_qid_mod = logs['seen_qid_mod']
        print(st.session_state.seen_qid_mod)
    except Exception as e:
        print('logs non trovati')

        pass
    finally:
            print('entro')
            st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
                model_path)
            st.session_state.reload = False

if 'entity' in st.session_state:
    st.title(f"Entity: {st.session_state.entity} - ({len(st.session_state.seen_qid_mod)}/356)")



# CSS custom per le card e i bottoni
st.markdown("""
    <style>
        .card {
            background-color: #f8f9fa;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
            margin-bottom: 1rem;
        }
        .card_rep {
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
            margin-bottom: 1rem;
        }
        .card-title {
            font-size: 20px;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        .card-item {
            padding: 0.25rem 0;
        }
        .rep-item {
            color: white;
        }
        .button-container {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin-top: 1rem;
        }
        .centered-buttons {
            display: flex;
            justify-content: center;
            gap: 10px; /* Distanza di 10px tra i bottoni */
            margin-top: 1rem;
        }
        .fr {
            display: flex;
            justify-content: center;
            margin: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# Colonne per le due liste
col1, col2 = st.columns(2)

with col1:
    with st.container():
        html_output = '<div class="card"><div class="card-title">Card A</div>'

        for idx, item in enumerate(st.session_state.lista_sx):
            predicate = item[0]
            objects =  item[1].split('|')
            prediction = item[2]


            html_output += '<div class="card-item">'
            html_output += f'<span>{idx+1} - <strong>{predicate}:</strong> </span>'
            for i,o in enumerate(objects):

                if i == 0:
                    html_output += '<span>' + o + '</span>'
                else:
                    html_output += '<span>||' + o + '</span>'

            html_output += '</div>'

        html_output += '</div>'

        st.markdown(html_output, unsafe_allow_html=True)

with col2:
    with st.container():
        st.markdown('<div><div class="card-title">Replacements</div>', unsafe_allow_html=True)

        for idx, item in enumerate(st.session_state.lista_dx):
            predicate = item[0]
            objects = item[1].split('|')
            prediction = item[2]

            label = f"{idx+1} - <strong>{predicate}</strong>: {' || '.join(objects)}" if predicate != '' else " "
            if predicate != st.session_state.lista_sx[idx][0]:
                label = f"{idx + 1} - <strong>Original: {st.session_state.lista_sx[idx][0]}</strong>: {' || '.join(st.session_state.lista_sx[idx][1].split('|'))} -- <strong>Replacement: {predicate}</strong>: {' || '.join(objects)}"

                st.markdown(f"{label}", unsafe_allow_html=True)
                # Chiave unica per ogni replacement (puoi usare anche qid+predicato se vuoi essere più preciso)
                key = f"feedback_{idx}"

                choice = st.radio(
                    "Feedback:",
                    ["—", "Yes", "No", "Both correct", "Both not correct"],
                    key=key,
                    horizontal=True,
                    label_visibility="collapsed"
                )

                # (opzionale) Salva il feedback in session_state
                if "replacement_feedback" not in st.session_state:
                    st.session_state.replacement_feedback = {}

                st.session_state.replacement_feedback[key] = choice
            else:


                st.markdown(f"{label}", unsafe_allow_html=True)
                # Chiave unica per ogni replacement (puoi usare anche qid+predicato se vuoi essere più preciso)
                key = f"feedback_lon_{idx}"

                choice = st.radio(
                    "Feedback:",
                    ["—", "Yes", "No"],
                    key=key,
                    horizontal=True,
                    label_visibility="collapsed"
                )

                # (opzionale) Salva il feedback in session_state
                if "replacement_feedback" not in st.session_state:
                    st.session_state.replacement_feedback = {}

                st.session_state.replacement_feedback[key] = choice

                # st.markdown("---")
        st.markdown('</div>', unsafe_allow_html=True)


# # Crea 3 colonne
col1, col2, col3 = st.columns(3)

# Primo bottone nella prima colonna
# with col1:
#     if st.button('Next'):
#         model = update_model(st.session_state.model,"A",st.session_state.card_original,st.session_state.card_replaced)
#         st.session_state.model = model
#         st.session_state.selection = 'A'
#         st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
#             f'{path_root}/data/facts/sgd_regressor_model_online_iter_{len(st.session_state.seen_qid_mod)}.pkl')
#         st.rerun()

        # Qui puoi chiamare una funzione
        # funzione1()

# Secondo bottone nella seconda colonna
with col3:
    if st.button('Next'):
        model = update_model(st.session_state.model,st.session_state.replacement_feedback,st.session_state.card_original,st.session_state.card_replaced)
        st.session_state.model = model
        st.session_state.reload = True
        # keys_to_reset = [k for k in st.session_state.replacement_feedback.keys() if k.startswith("feed")]
        # print(f'chiavi: {keys_to_reset}')
        # for k in keys_to_reset:
        #     st.session_state.replacement_feedback[k] = "—"
        # del st.session_state.replacement_feedback
        # keys_to_reset = [k for k in st.session_state.keys() if
        #                  k.startswith("feedback_") or k.startswith("feedback_lon_")]
        # for k in keys_to_reset:
        #     del st.session_state[k]
        #
        # if "replacement_feedback" in st.session_state:
        #     del st.session_state["replacement_feedback"]

        st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
             f'{path_root}/data/facts/models1/sgd_regressor_model_online_iter_{len(st.session_state.seen_qid_mod)}.pkl')


        st.rerun()
#
#         # funzione2()
#
# # Terzo bottone nella terza colonna
# show_extra_buttons = False
# with col3:
#     if st.button('The same'):
#         st.write('The same')
#         # funzione3()
# col4, col5, col6, col7,col8 = st.columns([1,1,1,1,1])
# with col7:
#     if st.button('Correct'):
#         model = update_model(st.session_state.model, "C", st.session_state.card_original, st.session_state.card_replaced)
#         st.session_state.model = model
#         st.session_state.selection = 'C'
#         st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(f'{path_root}/data/facts/sgd_regressor_model_online_iter_{len(st.session_state.seen_qid_mod)}.pkl')
#         st.rerun()
#
# with col8:
#     if st.button('Not correct'):
#         model = update_model(st.session_state.model, "D", st.session_state.card_original, st.session_state.card_replaced)
#         st.session_state.model = model
#         st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(f'{path_root}/data/facts/sgd_regressor_model_online_iter_{len(st.session_state.seen_qid_mod)}.pkl')
#         st.session_state.selection = 'D'
#         st.rerun()


