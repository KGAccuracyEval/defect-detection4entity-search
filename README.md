# Code and data for the CIKM 2025 paper: Scaling Trust: Veracity-Driven Defect Detection in Entity Search

This repository contains the code and the data related to the paper "Scaling Trust: Veracity-Driven Defect Detection in Entity Search" submitted at CIKM'25.
The runs related to DBpedia-entity v2 can be downloaded [here](https://github.com/iai-group/DBpedia-Entity/tree/master/runs/v2)
The runs and the fact ranking collection of the DBpedia-Fact can be downloaded [here](https://github.com/iai-group/DynamicEntitySummarization-DynES/))

The folder `code` contains the code related to eRank and ALADDIN.
The folder `data` contains the data necessary to run the scripts and ALADDIN. 

Before starting, download the runs at the links above. The runs for the DBpedia-Entity should be placed in `data/entities/runs/original` while those for DBpedia-Fact in `data/facts/runs/original`.

First, install the requirements. The code runs with Python > 3.8

````pip install -r requirements.txt````

We also suggest the installation of `trec_eval`, and to clone the repository [pyircor](https://github.com/eldrin/pyircor/tree/master) inside `code/erank/`

## ERank 
The code to create erank-based re-ranked runs is in the `code/erank` folder.
To create erank-based runs:

````python code/erank/main.py````

this will create the reranked runs. With trec_eval you can compute evaluation metrics as nDCG.

To obtain as output the main stats about ktau, tauAP, coehns' d and ttest:

````python code/erank/evaluation.py````




## ALADDIN
To perform offline training run the following script, setting `--test` which allows you to leave 1,000 sample for defect recommendation and defect detection experiments:

````python code/aladdin/aladdin.py --test````

This will automatically offline train the model, saving it inside the `data/facts/` folder.

To perform online training of aladdin, and annotate generated cards, run:

 ````streamlit run code/aladdin/app.py --browser.serverAddress localhost````

 This will automatically open a new browser window with streamlit based annotation interface. You are provided a set of cards to annotate. Every time that you annotate a new card, the model is updated and saved in the `data/facts/aladdin/models/` folder. At each iteration of online training it is also saved a session file which collects information about the performed annotation, such as the query and the performed annotation, in order to keep track of the user interaction. The session is saved in `data/facts/aladdin/sessions/`.

 ### Evaluation
 We evaluated ALADDIN on four tasks: defect detection, entity summmarization, entity card generation, defect recommmendation.
 #### Defect Detection 
 Defect detection experiments consisted in evaluating the performances on ALADDIN and comparing the performances of the model trained exclusively online to those of the model trained online.
 
 ````python code/aladdin/evaluation.py -task=defect_detection````
 
the script will print performances of ALADDIN online and offline.


 #### Entity Summarization
  In Entity Summarization we re-rank dynamic entity summarization system's runs, relying on ALADDIN's prediction. To create the re-ranked runs:
  
 ````python code/aladdin/evaluation.py -task=entity_summarization````
 
the script will generate and save the re-ranked runs whose performances can be assessed with `trec_eval`.

 #### Entity Card Generation
 In Entity Card generation we asked annotators to annotate 50 pairs of cards, requesting which card was more accurate.
 To run the annotation interface:
 
 ````streamlit run code/aladdin/app_test.py --browser.serverAddress localhost````

 The results will be saved in `data/facts/answers`.
 To get the majority vote results:
 
 ````python code/aladdin/evaluation.py -task=card_generation````

 
 #### Defect Recommendation
  In Defect Recommendation we rely on the predictions of ALADDIN to recommend problematic facts. To get the results in terms of Precision and Recall:
  
 ````python code/aladdin/evaluation.py -task=defect_recommendation````
 
the script will print performances of ALADDIN online and offline in the defect recommendation task.

