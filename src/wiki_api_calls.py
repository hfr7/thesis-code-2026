"""Wikipedia API Module - Functions for fetching and processing Wikipedia article data."""
from database import Database
import re
from urllib.parse import unquote
import random
import tldextract
import pandas as pd
import os
from datetime import datetime
import pickle
import requests
from collections import Counter

URL = "https://en.wikipedia.org/w/api.php"

def get_categories_by_page(title):
    """
    Retrieve Wikipedia categories for a page.
    
    Parameters:
    -----------
    title : str
        Wikipedia page title
        
    Returns:
    --------
    set
        Set of category titles
    """
    params = {"action": "query", "format": "json", "prop": "categories", "cllimit": "max", "titles": title}
    req = requests.get(url=URL, params=params).json()["query"]["pages"]
    key = list(req.keys())[0]
    return set(cat["title"] for cat in req[key]["categories"])

def get_data_by_category(category="Category:Climate change"):
    """
    Retrieve articles in a Wikipedia category.
    
    Parameters:
    -----------
    category : str, optional
        Category name (default: "Category:Climate change")
        
    Returns:
    --------
    list
        List of member articles
    """
    params = {"action": "query", "cmtitle": category, "cmlimit": "300", "list": "categorymembers", "format": "json"}
    req = requests.get(url=URL, params=params).json()["query"]
    return req['categorymembers']

def get_subcategories(cat):
    """
    Retrieve subcategories of a Wikipedia category.
    
    Parameters:
    -----------
    cat : str
        Category title
        
    Returns:
    --------
    list
        List of subcategory titles
    """
    params = {"action": "query", "cmtitle": cat, "cmlimit": "300", "list": "categorymembers", "format": "json", "cmtype": "subcat"}
    req = requests.get(url=URL, params=params).json()
    return [cat["title"] for cat in req['query']['categorymembers']]

def get_all_links_from_page(page):
    """
    Retrieve all internal links from a Wikipedia article.
    
    Parameters:
    -----------
    page : str
        Article title
        
    Returns:
    --------
    list
        List of linked article titles
    """
    params = {'format': 'json', 'action': 'query', 'prop': 'links', 'titles': page, 'plnamespace': "0", 'pllimit': '500'}
    linked_pages = list()
    while True:
        result = requests.get(URL, params=params).json()
        values = list(result["query"]["pages"].values())
        if len(values) > 0 and "links" in values[0]:
            linked_pages += [link["title"] for link in values[0]["links"]]
        if "continue" in result:
            params.update(result['continue'])
        else:
            break
    return linked_pages

def get_all_reverse_links_from_page(page):
    """
    Retrieve all pages that link to a given article.
    
    Parameters:
    -----------
    page : str
        Article title
        
    Returns:
    --------
    tuple
        (target_page_id, list of (source_id, source_title) tuples)
    """
    params = {'format': 'json', 'action': 'query', 'prop': 'linkshere', 'titles': page, 'lhnamespace': '0', 'lhlimit': '500'}
    linked_by_pages = list()
    child_target_page_id = -1
    while True:
        result = requests.get(URL, params=params).json()
        values = list(result["query"]["pages"].values())
        if len(values) != 1 or "linkshere" not in values[0]:
            break
        value = values[0]
        child_target_page_id = value["pageid"]
        linked_by_pages += [(link["pageid"], link["title"]) for link in value["linkshere"]]
        if "continue" in result:
            params.update(result['continue'])
        else:
            break
    return child_target_page_id, linked_by_pages

def get_parent_page_if_subsection(page):
    """
    Check if page is a redirect and get target.
    
    Parameters:
    -----------
    page : str
        Article title
        
    Returns:
    --------
    tuple or False
        (page_id, target_title) if redirect exists, False otherwise
    """
    params = {"action": "query", "format": "json", "titles": page, "redirects": ""}
    result = requests.get(URL, params=params).json()
    if "redirects" in result["query"]:
        if len(result["query"]["redirects"]) > 1:
            print("redirects larger than 1")
        else:
            page_id = list(result["query"]["pages"].values())[0]["pageid"]
            return (page_id, result["query"]["redirects"][0]["to"])
    return False

def crawl_scientific_references(db=None):
    """
    Crawl external references from Wikipedia articles and store in database.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    db.create_tables(False)
    distinct_articles = db.get_distinct_article_titles_from_network()
    _params = {"action": "query", "format": "json", "ellimit": "max", "prop": "extlinks"}
    for article in distinct_articles:
        title = article[0]
        copied_params = _params.copy()
        copied_params["titles"] = title
        extlinks_continue = True
        all_links = []
        page_id = -1
        while extlinks_continue:
            req = requests.get(url=URL, params=copied_params).json()
            if "continue" not in req:
                extlinks_continue = False
            else:
                copied_params.update(req["continue"])
            req_dict = dict(req["query"]["pages"])
            page_id = int(list(req_dict.keys())[0])
            list_extlinks = list(req_dict.values())[0]
            if "extlinks" in list_extlinks:
                all_links += list_extlinks["extlinks"]
        if len(all_links) == 0:
            db.insert_into_article_references(title, "EMPTY", None)
        num_scientific = extract_extlinks(all_links, title, db)
        db.insert_into_article_descriptor(page_id, article, len(all_links), num_scientific)

def extract_extlinks(ext_links, title, db):
    """
    Extract scientific identifiers from external links.
    
    Parameters:
    -----------
    ext_links : list
        List of external link dictionaries
    title : str
        Article title (for logging)
    db : Database
        Database connection
        
    Returns:
    --------
    int
        Count of scientific references found
    """
    num_scientific_ones = 0
    for link in ext_links:
        links_string = list(dict(link).values())[0]
        tag, identifier = "", ""
        if "doi" in links_string and "doi=10." not in links_string:
            identifier = extract_doi_identifier(links_string, title)
            tag = "DOI"
        elif "pubmed.ncbi.nlm.gov" in links_string:
            identifier = extract_pmid_identifier(links_string, title)
            tag = "PMID"
        elif "issn" in links_string:
            identifier = extract_issn_identifier(links_string, title)
            tag = "ISSN"
        if tag != "" and identifier != "":
            db.insert_into_article_references(title, tag, identifier)
            num_scientific_ones += 1
    return num_scientific_ones

def extract_doi_identifier(link, title):
    """
    Extract DOI identifier from link.
    
    Parameters:
    -----------
    link : str
        URL or link string
    title : str
        Article title (for logging)
        
    Returns:
    --------
    str
        DOI identifier or empty string if not found
    """
    doi_prefix = "/10."
    splitted = link.split(doi_prefix)
    if len(splitted) != 2:
        return ""
    return unquote(doi_prefix + splitted[-1])[1:]

def extract_pmid_identifier(link, title):
    """
    Extract PubMed ID from link.
    
    Parameters:
    -----------
    link : str
        URL string
    title : str
        Article title (for logging)
        
    Returns:
    --------
    str
        PubMed ID
    """
    splitted = link.split("/")
    return unquote(splitted[-1])

def extract_issn_identifier(link, title):
    """
    Extract ISSN identifier from link.
    
    Parameters:
    -----------
    link : str
        URL or link string
    title : str
        Article title (for logging)
        
    Returns:
    --------
    str
        ISSN identifier or empty string if not found
    """
    prefixes_to_test = ["/issn/", "&searchFor=", "&issn="]
    for prefix in prefixes_to_test:
        split = link.split(prefix)
        if prefix is prefixes_to_test[-1]:
            if len(split[-1]) == 9:
                return unquote(split[-1])
            second_split = split[-1].split("&")
            for inner_split in second_split:
                if len(inner_split) == 8:
                    inner_split = inner_split[:4] + "-" + inner_split[4:]
                if len(inner_split) == 9:
                    matched = re.match("^\d{4}\-\d{3}(\d|x|X)$", inner_split)
                    if matched:
                        return unquote(inner_split[0])
        if len(split) == 2:
            return unquote(split[-1])
    return ""

def create_reverse_hyperlink_graph(start_title, depth=3, db=None):
    """
    Create reverse hyperlink graph starting from article with specified depth.
    
    Parameters:
    -----------
    start_title : str
        Starting article title
    depth : int, optional
        Maximum graph depth (default: 3)
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    db.create_tables(False)
    next_target_links = [(-1, start_title)]
    for curr_depth in range(1, depth + 1):
        source_links = list()
        for target in next_target_links:
            target_title = target[1]
            target_id, links = get_all_reverse_links_from_page(target_title)
            for reference_link in links:
                source_id = reference_link[0]
                source_title = reference_link[1]
                is_redirect = get_parent_page_if_subsection(source_title)
                if is_redirect:
                    source_id = is_redirect[0]
                    source_title = is_redirect[1]
                source_links.append((source_id, source_title))
                node = {'source_id': source_id, 'target_id': target_id, 'source_title': source_title, 'target_title': target_title}
                db.add_reverse_hyperlink_node(node)
        print("finished depth {:2d}, amount of next target links {:6d}".format(curr_depth, len(source_links)))
        next_target_links = source_links
        random.shuffle(next_target_links)

def calculate_authors_per_article(db=None):
    """
    Calculate distinct editor count per article.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    articles = db.get_all_articles_from_article_descriptor()
    print(f"{len(articles)} articles to check")
    for idx, article in enumerate(articles):
        id = article[0]
        title = article[1]
        revs = get_revisions_of_article(title)
        if idx % 1000 == 0:
            print(f"{idx} articles done")

def get_revisions_of_article(title, params=None):
    """
    Retrieve revision history for Wikipedia article.
    
    Parameters:
    -----------
    title : str
        Article title
    params : dict, optional
        Custom API parameters (default: standard revision query)
        
    Returns:
    --------
    list
        List of revision dictionaries
    """
    if params is None:
        params = {"action": "query", "format": "json", "titles": title, "prop": "revisions", "rvprop": "user|userid", "rvlimit": "500"}
    users_edits = []
    while True:
        result = requests.get(URL, params=params)
        pages = result["query"]["pages"]
        key = list(result["query"]["pages"].keys())
        if len(key) <= 0:
            continue
        key = key[0]
        if key in pages and "revisions" in pages[key]:
            users_edits.extend(pages[key]["revisions"])
        if "continue" in result:
            params.update(result['continue'])
            continue
        break
    return users_edits

def store_revs(title, revs, db=None):
    """
    Store editor count from revisions in database.
    
    Parameters:
    -----------
    title : str
        Article title
    revs : list
        Revision list
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    user_num_edits_count = set()
    for rev in revs:
        if "user" not in rev:
            user_num_edits_count.add("hidden")
            continue
        user_name = rev["user"]
        user_num_edits_count.add(user_name)
    num_editors = len(user_num_edits_count)
    db.add_num_editors_to_article_descriptor(title, num_editors)

def check_empty_author_count(db=None):
    """
    Check and fill empty author counts for articles.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    articles = db.get_articles_with_n_editors(0)
    for article in articles:
        title = article[1]
        id = article[0]
        get_revisions_of_article(title)

def get_content_from_article(article_id, title):
    """
    Retrieve article text content from Wikipedia.
    
    Parameters:
    -----------
    article_id : int
        Wikipedia page ID
    title : str
        Article title
        
    Returns:
    --------
    str or None
        Article text or None if not found
    """
    param = {"format": "json", "titles": title, "prop": "extracts", "explaintext": "true", "action": "query"}
    res = requests.get(URL, params=param).json()
    res = res["query"]["pages"]
    if len(res.keys()) == 1 and int(list(res.keys())[0]) == article_id:
        return res[str(article_id)]["extract"]
    print(f"{article_id} article not found")
    return None

def clean_text(text):
    """
    Clean and normalize text.
    
    Parameters:
    -----------
    text : str
        Raw text
        
    Returns:
    --------
    str
        Cleaned text (lowercase, punctuation removed, whitespace normalized)
    """
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_references_of_article(title):
    """
    Retrieve external links from Wikipedia article.
    
    Parameters:
    -----------
    title : str
        Article title
        
    Returns:
    --------
    list
        List of external link dictionaries
    """
    _params = {"action": "query", "format": "json", "ellimit": "max", "prop": "extlinks", "titles": title}
    all_links = []
    extlinks_continue = True
    while extlinks_continue:
        req = requests.get(url=URL, params=_params).json()
        if "continue" not in req:
            extlinks_continue = False
        else:
            _params.update(req["continue"])
        req_dict = dict(req["query"]["pages"])
        list_extlinks = list(req_dict.values())[0]
        if "extlinks" in list_extlinks:
            all_links += list_extlinks["extlinks"]
    return all_links

def calculate_average_reputation_score_of_articles(db, reputation_scores_path):
    """
    Calculate average trustworthiness scores for articles based on domain reputations.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    reputation_scores_path : str, optional
        Path to reputation scores CSV file
    """
    if db is None:
        db = Database()
    articles = db.get_all_articles_from_article_descriptor()
    reputation_scores = pd.read_csv(reputation_scores_path, header=0)
    for idx, (id, title) in enumerate(articles):
        all_links = get_references_of_article(title)
        try:
            parsed_domains = list(get_set_of_domains(all_links).values())
            if len(parsed_domains) == 0:
                continue
            num_scores_found, average_score = find_and_calculate_average_reputation_score_of_articles(parsed_domains, reputation_scores)
            db.set_average_reputation_score(id, average_score, num_scores_found, len(parsed_domains))
            print(f"{idx}/{len(articles)}")
        except Exception as e:
            print(f"Exception at: {title}, {e}")

def get_set_of_domains(references):
    """
    Extract unique domains from reference links.
    
    Parameters:
    -----------
    references : list
        List of reference dictionaries with link values
        
    Returns:
    --------
    dict
        Dictionary mapping domains to 1
    """
    parsed_domains_dict = dict()
    for ref in references:
        link = list(ref.values())
        if len(link) == 0:
            continue
        parsed = tldextract.extract(link[0])
        domain = parsed.domain + "." + parsed.suffix
        parsed_domains_dict[domain] = 1
    return parsed_domains_dict

def find_and_calculate_average_reputation_score_of_articles(domains, data):
    """
    Calculate average reputation score for set of domains.
    
    Parameters:
    -----------
    domains : list
        List of domain names
    data : pd.DataFrame
        DataFrame with domain reputation scores
        
    Returns:
    --------
    tuple
        (count of domains with scores, average score)
    """
    num_found_rep_score_domains = 0
    sum_scores = 0
    for domain in domains:
        filtered_data = data[data['domain'] == domain]
        if filtered_data.empty:
            continue
        if len(filtered_data) > 1:
            continue
        if len(filtered_data["PC1"]) != 1:
            continue
        sum_scores += filtered_data["PC1"].iloc[0]
        num_found_rep_score_domains += 1
    average_score = sum_scores / num_found_rep_score_domains if num_found_rep_score_domains > 0 else -1
    return num_found_rep_score_domains, average_score

def get_bots(bot_cache_path):
    """
    Retrieve list of Wikipedia bots, with caching.
    
    Parameters:
    -----------
    bot_cache_path : str, optional
        Path to cached bot list
        
    Returns:
    --------
    list
        List of bot usernames
    """
    if os.path.exists(bot_cache_path):
        with open(bot_cache_path, 'rb') as fp:
            return pickle.load(fp)
    params = {"action": "query", "format": "json", "cmtitle": "Category:All_Wikipedia_bots", "list": "categorymembers"}
    bot_names = []
    while True:
        result_bots = requests.get(URL, params=params).json()
        if "continue" in result_bots:
            params.update(result_bots["continue"])
        else:
            break
        if "query" not in result_bots or "categorymembers" not in result_bots["query"]:
            continue
        for item in result_bots["query"]["categorymembers"]:
            if "title" not in item:
                continue
            splitted = item["title"].split("User:")
            if len(splitted) < 2:
                continue
            bot_names.append(splitted[1])
    with open(bot_cache_path, 'wb') as fp:
        pickle.dump(bot_names, fp)
    return bot_names

def get_number_bot_and_user_edits(db=None):
    """
    Count bot, user, and anonymous edits per article.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    bots = get_bots()
    articles = db.get_articles_with_empty_distinct_bot_user_anon_count()
    idx = 0
    for article_id, title in articles:
        revs = get_revisions_of_article(title)
        bot_count = set()
        user_count = set()
        anonymous_count = set()
        idx += 1
        for rev in revs:
            if "user" not in rev:
                continue
            user_name = rev["user"]
            is_bot = next((item for item in bots if item == user_name), False)
            if is_bot:
                bot_count.add(user_name)
                continue
            if "anon" in rev:
                anonymous_count.add(rev["user"])
                continue
            user_count.add(user_name)
        db.set_bot_user_anon_count(article_id, title, len(bot_count), len(user_count), len(anonymous_count))
        if idx % 5000 == 0:
            print(f"{idx}/{len(articles)} ")

def calculate_specified_bot_count(bot_names=None, db=None):
    """
    Calculate edit counts for specific bots across articles.
    
    Parameters:
    -----------
    bot_names : list, optional
        List of bot names to track (default: major bots)
    db : Database, optional
        Database connection (creates new if None)
    """
    if bot_names is None:
        bot_names = ["ClueBot NG", "ClueBot III", "AnomieBOT", "Citation bot", "SineBot", "SDZeroBot", "XLinkBot"]
    if db is None:
        db = Database()
    bots = get_bots()
    articles = db.get_articles_with_empty_bot_counts()
    finished = 0
    print(f"Found {len(articles)} articles")
    for page_id, title, unique_bot_count, total_unique_author_count in articles:
        revs = get_revisions_of_article(title)
        total_anon_count = 0
        total_bot_count = 0
        bot_count = {bot: 0 for bot in bot_names}
        for rev in revs:
            if "user" not in rev:
                continue
            user_name = rev["user"]
            is_bot = next((item for item in bots if item == user_name), False)
            if is_bot:
                total_bot_count += 1
                bot_name = rev["user"]
                if bot_name in bot_names:
                    bot_count[bot_name] += 1
                continue
            if "anon" in rev:
                total_anon_count += 1
                continue
        num_revs = len(revs)
        unique_bot_relation = unique_bot_count / total_unique_author_count if total_unique_author_count > 0 else 0
        total_bot_relation = total_bot_count / num_revs if num_revs > 0 else 0
        total_anon_relation = total_anon_count / num_revs if num_revs > 0 else 0
        db.set_article_descriptor_bot_counts(title, bot_count["ClueBot NG"], bot_count["ClueBot III"], bot_count["AnomieBOT"],
                                             bot_count["Citation bot"], bot_count["SineBot"], bot_count["SDZeroBot"], bot_count["XLinkBot"],
                                             unique_bot_relation, total_bot_relation, total_anon_relation, num_revs)
        if finished % 10000 == 0:
            print(f"{finished}/{len(articles)} ")
        finished += 1

def fetch_wikipedia_article_length(db=None):
    """
    Fetch and store article text lengths from Wikipedia.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    articles = db.get_articles_with_empty_article_length()
    params = {"action": "query", "prop": "info", "format": "json"}
    print(f"{len(articles)} articles")
    idx = 0
    for page_id, title in articles:
        params["titles"] = title
        result = requests.get(URL, params=params).json()
        if "query" not in result or "pages" not in result["query"]:
            continue
        result = result["query"]["pages"]
        if idx % 5000 == 0:
            print(f"{idx}/{len(articles)} ")
        idx += 1
        if str(page_id) in result and "length" in result[str(page_id)]:
            length = result[str(page_id)]["length"]
            db.set_article_length(title, length)
            continue
        if len(result.values()) == 1:
            print(f"'{title}' has a different id: {page_id}, {list(result.keys())[0]}")
            val = list(result.values())[0]
            if "length" in val:
                length = val["length"]
                db.set_article_length(title, length)

def fetch_top_k_bot_counts(k=20, db=None):
    """
    Calculate top k bots by edit count for each article.
    
    Parameters:
    -----------
    k : int, optional
        Number of top bots to retrieve (default: 20)
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    bots = get_bots()
    articles = db.get_all_articles_from_article_descriptor()
    idx = 0
    print(f"Found {len(articles)} articles")
    for page_id, title in articles:
        curr_bot_count = {}
        revs = get_revisions_of_article(title)
        for rev in revs:
            if "user" not in rev:
                continue
            user_name = rev["user"]
            is_bot = next((item for item in bots if item == user_name), False)
            if not is_bot:
                continue
            if user_name not in curr_bot_count:
                curr_bot_count[user_name] = 0
            curr_bot_count[user_name] += 1
        for bot_name, bot_count in sorted(curr_bot_count.items(), key=lambda item: item[1])[:k]:
            db.insert_into_bot_count_table(title, bot_name, bot_count)
        if idx % 5000 == 0:
            print(f"{idx}/{len(articles)} done")
        idx += 1

def check_certain_article_references(db=None):
    """
    Analyze domain references in articles with specific trustworthiness scores.
    
    Collects domains from borderline articles (0.35-0.45 trustworthiness)
    and checks domain presence in other articles.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    cluster, other = db.get_trustworthiness_cluster()
    non_cluster_domains = fetch_domains(other)
    check_which_domains_have_score(non_cluster_domains, False)

def fetch_domains(articles, db=None):
    """
    Extract and count domain occurrences across articles.
    
    Parameters:
    -----------
    articles : list
        List of article tuples (id, title)
    db : Database, optional
        Database connection (for logging)
        
    Returns:
    --------
    dict
        Dictionary mapping domain names to occurrence counts
    """
    print(f"Fetching domains of {len(articles)} articles")
    idx = 0
    num_references_total = 0
    domains_with_count = dict()
    domains_count = 0
    for article in articles:
        idx += 1
        if idx % 5000 == 0:
            print(f"{idx}/{len(articles)} done")
            print(datetime.now())
        title = article[1]
        all_links = get_references_of_article(title)
        num_references_total += len(all_links)
        if len(all_links) == 0:
            continue
        articles_domain_count = get_set_of_domains(all_links)
        domains_count += len(articles_domain_count)
        domains_with_count = dict(Counter(articles_domain_count) + Counter(domains_with_count))
    print(f"In total {num_references_total} references and {domains_count} domains")
    return domains_with_count

def check_which_domains_have_score(domains, is_cluster, reputation_scores_path, db=None):
    """
    Check which domains have reputation scores and store in database.
    
    Parameters:
    -----------
    domains : dict
        Dictionary mapping domains to counts
    is_cluster : bool
        Whether domains are from cluster articles
    reputation_scores_path : str, optional
        Path to reputation scores CSV file
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    reputation_scores = pd.read_csv(reputation_scores_path, header=0)
    domains_with_score_count = 0
    for domain, count in domains.items():
        filtered_data = reputation_scores[reputation_scores['domain'] == domain]
        if filtered_data.empty:
            continue
        domains_with_score_count += 1
        if is_cluster:
            db.insert_into_domain_count_table(domain, count, 0)
        else:
            db.insert_into_domain_count_table(domain, 0, count)
    print(f"{domains_with_score_count} domains have score")

def fetch_talk_page_count_and_age(db=None):
    """
    Fetch and store talk page revision counts for articles.
    
    Parameters:
    -----------
    db : Database, optional
        Database connection (creates new if None)
    """
    if db is None:
        db = Database()
    articles = db.get_all_articles_from_article_descriptor()
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "rvprop": "user|userid",
        "rvlimit": "500"
    }
    for page_id, title in articles:
        params["titles"] = "Talk:" + title
        revisions = get_revisions_of_article(title, params)
        db.updated_talk_page_revision_count(title, len(revisions))

