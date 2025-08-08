import pickle
import pandas as pd
import streamlit as st
import random
import sys
import numpy as np
import os

random_stat = 42
random.seed(random_stat)         # Python's built-in random
np.random.seed(random_stat)



# Aggiunge la directory principale al path
sys.path.append('.')
import json
# transE sui facts
path_root = '.'


# carico l'ultimo modello salvato online. se non ce ne sono carico quello offline

answers = json.load(open(f'{path_root}/data/answers/answers.json','r'))
qids_models = list(answers.keys())
relin_split = [tuple([q.split('_relin')[0],'relin']) for q in qids_models if 'relin' in q]
imp_split = [tuple([q.split('_ranking_imp_t100_d2_cv')[0],'ranking_imp_t100_d2_cv']) for q in qids_models if 'ranking_imp_t100_d2_cv' in q]
uti_split = [tuple([q.split('_ranking_utility_t100_d3_cv')[0],'ranking_utility_t100_d3_cv']) for q in qids_models if 'ranking_utility_t100_d3_cv' in q ]
rel_split = [tuple([q.split('_ranking_rel_t100_d2_cv')[0],'ranking_rel_t100_d2_cv']) for q in qids_models if 'ranking_rel_t100_d2_cv' in q]
qids_models = rel_split + relin_split + uti_split + imp_split
st.session_state.seen_qid_mod = qids_models
print('first')
print(st.session_state.seen_qid_mod)
print('\n\n')
original_path = f'{path_root}/data/facts/original_00.csv'
replaced_path = f'{path_root}/data/facts/replaced_00_online.csv'
original,replaced = pd.read_csv(original_path),pd.read_csv(replaced_path)



print('seen_qid_mod',st.session_state.seen_qid_mod)
st.set_page_config(page_title=f"Entity cards", layout="wide")

import json
def update_model(user_choice):
    print('update')
    print(st.session_state.seen_qid_mod)
    print(st.session_state.query_sel)
    print(st.session_state.model_sel)
    path_resp = f'{path_root}/data/answers/answers.json'
    data = json.load(open(path_resp,'r'))
    data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = {}
    if user_choice == 'A':
        if st.session_state.status[0] == 1:
            data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = 'B'
        else:
            data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = 'A'
    elif user_choice == 'B':
        if st.session_state.status[1] == 1:
            data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = 'B'
        else:
            data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = 'A'

    elif user_choice == 'C':
        print('user selected C')
        data[f'{st.session_state.query_sel}_{st.session_state.model_sel}'] = 'C'


    print('online')
    print(data)
    path_resp = f'{path_root}/data/answers/answers.json'
    json.dump(data,open(path_resp,'w'),indent=4)







def generate_lists(original,replaced):

    print('sono qua')
    print(st.session_state.seen_qid_mod)


    quer = original[['qid','model']].drop_duplicates().values.tolist()
    tup = random.choice(quer)
    while True:
        while tuple(tup) in st.session_state.seen_qid_mod:
            tup = random.choice(quer)

        if  tup not in st.session_state.seen_qid_mod:
            print(tup[0])
            print(tup[1])
            query_sel = tup[0]
            model_sel = tup[1]

            print('seen: ',st.session_state.seen_qid_mod)
            st.session_state.query_sel = query_sel
            st.session_state.model_sel = model_sel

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
                entity = entity[0]
                return card_original, card_replaced, entity,card_original_0, card_replaced_0
            else:
                break




# Inizializza sessione
print('eccomi')
lista_sx, lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
    original,replaced)
status = [0,1]

if random.choice([True, False]):
    # Ordine normale: sx a sinistra, dx a destra
    st.session_state.lista_sx = lista_sx
    st.session_state.lista_dx = lista_dx
    st.session_state.status = [0, 1]
else:
    # Ordine invertito: dx a sinistra, sx a destra
    # st.session_state.lista_sx = lista_sx
    # st.session_state.lista_dx = lista_dx
    # st.session_state.status = [0, 1]
    st.session_state.lista_sx = lista_dx
    st.session_state.lista_dx = lista_sx
    st.session_state.status = [1, 0]


if 'entity' in st.session_state:
    st.title(f"Entity: {st.session_state.entity} - {len(st.session_state.seen_qid_mod)} / {len(original[['qid','model']].drop_duplicates())}")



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
        .card-title {
            font-size: 20px;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        .card-item {
            padding: 0.25rem 0;
            border-bottom: 1px solid #e0e0e0;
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

        for item in st.session_state.lista_sx:
            predicate = item[0]
            objects =  item[1].split('|')
            prediction = item[2]


            html_output += '<div class="card-item">'
            html_output += f'<span><strong>{predicate}:</strong> </span>'
            for i,o in enumerate(objects):

                if i == 0:
                    html_output += '<span>' + o + '</span>'
                else:
                    html_output += '<span>, ' + o + '</span>'

            html_output += '</div>'

        html_output += '</div>'

        st.markdown(html_output, unsafe_allow_html=True)

with col2:
    with st.container():
        html_output = '<div class="card"><div class="card-title">Card B</div>'

        for item in st.session_state.lista_dx:
            predicate = item[0]
            objects =  item[1].split('|')
            prediction = item[2]

            html_output += '<div class="card-item">'
            html_output += f'<span><strong>{predicate}:</strong> </span>'
            for i,o in enumerate(objects):
                if i == 0:
                    html_output += '<span>' + o + '</span>'
                else:
                    html_output += '<span>,' + o + '</span>'

            html_output += '</div>'

        html_output += '</div>'

        st.markdown(html_output, unsafe_allow_html=True)

# Crea 3 colonne
col1, col2, col3 = st.columns(3)

# Primo bottone nella prima colonna
with col1:
    if st.button('Card A'):
        update_model("A")
        st.session_state.selection = 'A'
        # st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
        #     original,replaced)
        st.rerun()

        # Qui puoi chiamare una funzione
        # funzione1()

# Secondo bottone nella seconda colonna
with col2:
    if st.button('Card B'):
        update_model("B")
        # st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
        #     original,replaced)
        st.rerun()

        # funzione2()

# Terzo bottone nella terza colonna
show_extra_buttons = False
with col3:
    if st.button('The same'):
        model = update_model("C")
        # st.session_state.lista_sx, st.session_state.lista_dx, st.session_state.entity, st.session_state.card_original, st.session_state.card_replaced = generate_lists(
        #     original,replaced)
        st.rerun()



