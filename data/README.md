
### Edge lists: Baseline, Reverse, Filtered

| Column                          | Description                                                                                            |
|---------------------------------|--------------------------------------------------------------------------------------------------------|
| source                          | id of source node                                                                                      |
| target                          | id of target node                                                                                      |
| source_title                    | title of source                                                                                        |
| target_title                    | title of target                                                                                        |
| jaccard_index_common_references | metric of how many scientific references do have source and target in common based on jaccard  formula |

### Article Descriptor
| Column name                    | Description                                                                                   |
|--------------------------------|-----------------------------------------------------------------------------------------------|
| page_id                        | the main id of the article                                                                    |
| title                          | name of the article                                                                           |
| total_references               | number of total references returned by the api.                                               |
| scientific_references          | number of scientific references (DOI; ISSN). This includes duplicates                         |
| avg_reputation_score           | Average reputation score calculated from all references which are in the paper of jana lasser |
| number_references_rep_score    | number of references which have a reputation score in the database of jana lasser             |
| num_distinct_reference_domains | number of unqiue domains references in an article                                             |
| bot_count                      | number of revisions made by a bot                                                             |
| anon_count                     | number of revision made by anonymus users                                                     |
| user_count                     | number of revisions made by user which are neither bot nor anonym                             |
| unique_bot_relation            | realtion between unique bot count and total human count                                       |
| absolute_bot_relation          | percentage of how man revisions are made by bots taking all revisions into account            |
| total_revision                 | number of total revisions                                                                     |
| absolute_anon_relation         | percentage of revisions made by anonymous user                                                |

## Top 20 Bot Count

| Column   | Description                                     |
|----------|-------------------------------------------------|
| bot_name | Name of bot                                     |
| title    | Wikipedia article title                         |
| count    | Count how often a bot occurred in the revisions |

### Bot classes

| Column    | Description                                              |
|-----------|----------------------------------------------------------|
| bot_name  | Name of bot                                              |
| total_sum | Sum of all occurances accross all articles and revisions |
| category  | Category based on "The Roles Bots Play in Wikipedia"^1   |



^1 Lei (Nico) Zheng, Christopher M. Albano, Neev M. Vora, Feng Mai, and Jeffrey V. Nickerson. 2019. The Roles Bots Play in Wikipedia. Proc. ACM Hum.-Comput. Interact. 3, CSCW, Article 215 (November 2019), 20 pages. https://doi.org/10.1145/3359317
