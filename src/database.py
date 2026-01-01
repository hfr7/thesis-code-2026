"""
Database Module

This module provides a PostgreSQL database wrapper class for managing article metadata,
network data, references, bot counts, and trustworthiness scores. It handles all database
operations for the article analysis system.
"""

import psycopg2

# Default database connection parameters
HOST = "localhost"
PORT = 5432
USER_NAME = "postgres"
PASSWORD = "postgres"
DATABASE = "postgres"


class Database:
    """
    PostgreSQL database wrapper for article and network data management.
    
    Provides methods for inserting and retrieving article metadata, network edges,
    references, bot statistics, and trustworthiness scores from a PostgreSQL database.
    
    Attributes:
    -----------
    db_connection : psycopg2.connection
        Active database connection
    cursor : psycopg2.cursor
        Database cursor for executing queries
    """

    def __init__(self, database=DATABASE, host=HOST, port=PORT, user=USER_NAME, password=PASSWORD, drop_tables=True):
        """
        Initialize database connection.
        
        Establishes a connection to PostgreSQL database with specified credentials
        and initializes a cursor for query execution.
        
        Parameters:
        -----------
        database : str, optional
            Database name (default: "postgres")
        host : str, optional
            Database host address (default: "localhost")
        port : int, optional
            Database port (default: 5432)
        user : str, optional
            Database user (default: "postgres")
        password : str, optional
            Database password (default: "postgres")
        drop_tables : bool, optional
            Whether to drop existing tables on initialization (default: True)
        """
        self.db_connection = psycopg2.connect(
            database=database,
            port=port,
            host=host,
            user=user,
            password=password,
        )
        self.cursor = self.db_connection.cursor()
        #self.create_tables(drop_tables)

    def __del__(self):
        """Destructor to ensure database connection is properly closed."""
        self.close_connection()

    def create_tables(self, drop_tables=False):
        """
        Create database tables for article and network data.
        
        Creates tables for article descriptors, references, hyperlink graphs,
        nodes, and pseudoscientific papers. Optionally drops existing tables first.
        
        Parameters:
        -----------
        drop_tables : bool, optional
            If True, drop existing tables before creating new ones (default: False)
        """
        if drop_tables:
            self.cursor.execute("""
                DROP TABLE IF EXISTS arctles, article_descriptor CASCADE;
            """)
            self.cursor.execute("""
                DROP TABLE IF EXISTS hyperlink_graph CASCADE;
            """)
            self.cursor.execute("""
                DROP TABLE IF EXISTS nodes;
            """)
            self.cursor.execute("""
                DROP TABLE IF EXISTS pseudoscientific_papers;
            """)
            self.cursor.execute("""
                DROP TABLE IF EXISTS article_references;
            """)
            self.cursor.execute("""
                DROP TABLE IF EXISTS references_network;
            """)

            self.db_connection.commit()

        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS article_descriptor (
            page_id INTEGER NOT NULL PRIMARY KEY,
            title varchar(256) NOT NULL,
            total_references INTEGER,
            scientific_references INTEGER
            )
            """)


        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS article_references (
            article_title TEXT NOT NULL,
            identifier_tag VARCHAR(32) NOT NULL,
            identifier TEXT
            )
            """
        )

        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS reverse_hyperlink_graph (
            source INTEGER NOT NULL,
            target INTEGER NOT NULL,
            source_title TEXT NOT NULL,
            target_title TEXT NOT NULL
            )
        """)
        self.db_connection.commit()
        return

    def close_connection(self):
        """Close the database connection and cursor."""
        self.cursor.close()
        self.db_connection.close()

    def insert_into_article_descriptor(self, page_id, text, total_references, scientific_references):
        """
        Insert article metadata into article_descriptor table.
        
        Inserts or updates article information including page ID, title, and reference counts.
        Skips insertion if article already exists.
        
        Parameters:
        -----------
        page_id : int
            Unique Wikipedia page ID
        text : str
            Article title
        total_references : int
            Total number of references in article
        scientific_references : int
            Number of scientific references
        """
        self.cursor.execute("""
            SELECT * FROM article_descriptor
            where page_id = %s
        """, (page_id,))

        result = self.cursor.fetchone()

        if result is not None:
            return

        self.cursor.execute(
            """
            INSERT INTO article_descriptor (page_id, title, total_references, scientific_references)
            VALUES(%s, %s, %s, %s)
            """,
            (page_id, text, total_references, scientific_references)
        )
        self.db_connection.commit()

        return

    def insert_into_network_db(self, article_id, referenced_id, weight=1):
        """
        Insert edge into hyperlink network.
        
        Records a directed edge from one article to another with optional weight.
        
        Parameters:
        -----------
        article_id : int
            Source article page ID
        referenced_id : int
            Target article page ID
        weight : int, optional
            Edge weight/count (default: 1)
        """
        self.cursor.execute(
            """
            INSERT INTO hyperlink_graph (source, target, weight)
            VALUES(%s, %s, %s)
            """,
            (article_id, referenced_id, weight)
        )
        self.db_connection.commit()

    def insert_into_nodes(self, article_id):
        """
        Insert article node into nodes table.
        
        Parameters:
        -----------
        article_id : int
            Wikipedia page ID
        """
        self.cursor.execute(
            """
            INSERT INTO nodes (article_id)
            VALUES (%s)
            """,
            (article_id,)
        )
        self.db_connection.commit()

    def insert_into_categories(self, cat):
        """
        Insert article category.
        
        Parameters:
        -----------
        cat : str
            Category name
        """
        self.cursor.execute(
            """
            INSERT INTO categories (category)
            VALUES (%s)
            """,
            (cat,)
        )
        self.db_connection.commit()

    def insert_into_suspicious_article(self, article):
        """
        Mark article as suspicious.
        
        Parameters:
        -----------
        article : int
            Article page ID
        """
        self.cursor.execute(
            """
            INSERT INTO suspicious_article (article_id)
            """
            , (article,)
        )
        self.db_connection.commit()

    def insert_into_article_references(self, title, tag, identifier):
        """
        Insert article reference with identifier.
        
        Records a reference from an article with optional DOI/ISSN identifier.
        Skips insertion if reference already exists.
        
        Parameters:
        -----------
        title : str
            Article title
        tag : str
            Identifier type (e.g., "DOI", "ISSN")
        identifier : str
            Identifier value
        """
        self.cursor.execute("""
                    SELECT * FROM article_references
                    where article_title = %s and identifier = %s and identifier_tag = %s
                """, (title, identifier, tag))

        result = self.cursor.fetchone()

        if result is not None:
            return

        self.cursor.execute(
            """
            INSERT INTO article_references (article_title, identifier_tag, identifier)
            VALUES (%s, %s, %s)
            """
            , (title, tag, identifier)
        )
        self.db_connection.commit()

    def insert_into_article_error(self, article, missing, faulty, false_category):
        """
        Record article processing errors.
        
        Parameters:
        -----------
        article : str
            Article title
        missing : int
            Number of missing references
        faulty : int
            Number of faulty references
        false_category : int
            Number of incorrectly categorized items
        """
        self.cursor.execute(
            """
            INSERT INTO article_error (article_title, missing, faulty_references, false_category)
            VALUES (%s, %s, %s, %s)
            """
            , (article, missing, faulty, false_category)
        )
        self.db_connection.commit()

    def store_references(self, page_references):
        """
        Batch insert multiple article references into network.
        
        Parameters:
        -----------
        page_references : dict
            Dictionary with keys (article_id, referenced_id) and values as weights
        """
        for key in page_references.keys():
            article_id = key[0]
            referenced_id = key[1]
            weight = page_references[key]
            self.insert_into_network_db(article_id, referenced_id, weight)

    def pseudo_scientific_contains_title_author_pair(self, authors, title, link):
        """
        Check if pseudoscientific paper already exists in database.
        
        Parameters:
        -----------
        authors : str
            Paper authors
        title : str
            Paper title
        link : str
            Paper URL/link
            
        Returns:
        --------
        bool
            True if paper exists, False otherwise
        """
        self.cursor.execute(
            f"""
            select exists(select * from pseudoscientific_papers where title = %s and authors = %s or link = %s)
            """,
            (title, authors, link)
        )
        result = self.cursor.fetchone()
        return result[0]

    def insert_into_pseudo_scientific_papers(self, title, authors, link):
        """
        Insert pseudoscientific paper record.
        
        Parameters:
        -----------
        title : str
            Paper title
        authors : str
            Paper authors
        link : str
            Paper URL/link
        """

        self.cursor.execute(
            """
            INSERT INTO pseudoscientific_papers (title, authors, link)
            VALUES(%s, %s, %s)
            """,
            (title, authors, link)
        )
        self.db_connection.commit()

    def get_distinct_article_titles_from_network(self, network="baseline"):
        """
        Retrieve article titles in network but not in descriptor.
        
        Parameters:
        -----------
        network : str, optional
            Network table name (default: "baseline")
            
        Returns:
        --------
        list
            Article titles appearing in network but not in article_descriptor
        """
        self.cursor.execute(
            """
            select * from (select source_title from """ + network + """
            union
            select target_title from """ + network + """) as AllArticles
             except select title from article_descriptor
            """
        )
        return self.cursor.fetchall()

    def get_distinct_articles_from_article_descriptor(self):
        """
        Retrieve articles with missing editor information.
        
        Returns:
        --------
        list
            Tuples of (title, page_id) for articles without editor counts
        """
        self.cursor.execute("""
            SELECT title, page_id FROM article_descriptor where num_editors is null
        """)
        return self.cursor.fetchall()

    def get_pseudo_scientific_articles(self):
        """
        Retrieve all pseudoscientific paper records.
        
        Returns:
        --------
        list
            All pseudoscientific paper entries
        """
        self.cursor.execute(
            """
            select * from pseudoscientific_papers
            """
        )
        return self.cursor.fetchall()

    def get_source_target_pairs_from_link_network(self):
        """
        Retrieve source-target pairs from link network.
        
        Returns:
        --------
        list
            Tuples of (source_title, target_title) pairs
        """
        self.cursor.execute(
            """
            select source_title, target_title from cc_ids_title_depth
            
            """
        )
        return self.cursor.fetchall()

    def get_article_reference_by_title(self, title):
        """
        Retrieve all references for an article by title.
        
        Parameters:
        -----------
        title : str
            Article title
            
        Returns:
        --------
        list
            Reference records for the article
        """
        self.cursor.execute("""
            select * from article_references where title = %s
            """, (title,)
        )

        return self.cursor.fetchall()

    def get_distinct_references_with_doi_or_issn_identifier(self):
        """
        Retrieve articles with both DOI and ISSN identifiers.
        
        Returns:
        --------
        list
            Article titles with complete identifier information
        """
        self.cursor.execute("""
            select distinct article_title  from article_references 
            where issn_identifier is not null and doi_identifier is not null
        """)

        return self.cursor.fetchall()

    def has_common_doi_identifier(self, a1, a2):
        """
        Find common DOI identifiers between two articles.
        
        Parameters:
        -----------
        a1 : str
            First article title
        a2 : str
            Second article title
            
        Returns:
        --------
        list
            Common DOI identifiers
        """
        self.cursor.execute("""
            select distinct a1.doi_identifier
            from (select * from article_references where article_title = %s) as a1,
            (select * from article_references where article_title = %s) as a2 where a1.doi_identifier = a2.doi_identifier
        """, (a1, a2))

        return self.cursor.fetchall()

    def has_common_issn_identifier(self, a1, a2):
        """
        Find common ISSN identifiers between two articles.
        
        Parameters:
        -----------
        a1 : str
            First article title
        a2 : str
            Second article title
            
        Returns:
        --------
        list
            Common ISSN identifiers
        """
        self.cursor.execute("""
            select distinct a1.issn_identifier
            from (select * from article_references where article_title = %s) as a1,
            (select * from article_references where article_title = %s) as a2 where a1.issn_identifier = a2.issn_identifier
        """, (a1, a2))

        return self.cursor.fetchall()

    def get_number_scientific_references(self, article):
        """
        Retrieve count of scientific references for an article.
        
        Parameters:
        -----------
        article : str
            Article title
            
        Returns:
        --------
        tuple
            Single row with scientific reference count
        """
        self.cursor.execute(
            """
            select distinct scientific_references from article_references where article_title = %s
            """,
            (article,)
        )

        return self.cursor.fetchone()

    def get_source_and_target_title_from_network(self, network="baseline"):
        """
        Retrieve all source-target pairs from a network table.
        
        Parameters:
        -----------
        network : str, optional
            Network table name (default: "baseline")
            
        Returns:
        --------
        list
            Tuples of (source_title, target_title)
        """
        self.cursor.execute(
            """
            select source_title, target_title from """ + network
        )

        return self.cursor.fetchall()

    def get_number_common_references(self, article1, article2):
        """
        Count references shared between two articles.
        
        Parameters:
        -----------
        article1 : str
            First article title
        article2 : str
            Second article title
            
        Returns:
        --------
        list
            Shared reference identifiers with counts
        """
        self.cursor.execute(
            """
            SELECT identifier, count(*)
                FROM article_references
                WHERE article_references.article_title IN (%s, %s) and identifier is not null
                GROUP BY identifier having count(distinct article_title) = 2
            """, (article1, article2)
        )

        return self.cursor.fetchall()

    def get_distinct_count_of_common_references(self, article1, article2):
        """
        Get total count of distinct common references between articles.
        
        Parameters:
        -----------
        article1 : str
            First article title
        article2 : str
            Second article title
            
        Returns:
        --------
        tuple
            Single row with count of common references
        """
        self.cursor.execute(
            """
                select count(distinct(identifier)) from article_references
                 where article_title = %s or article_title = %s
            """,
            (article1, article2)
        )

        return self.cursor.fetchone()

    def insert_jaccard_index_common_references_to_network(self, source_title, target_title, jaccard_index, network="baseline"):
        """
        Update network edge with Jaccard index similarity score.
        
        Parameters:
        -----------
        source_title : str
            Source article title
        target_title : str
            Target article title
        jaccard_index : float
            Computed Jaccard similarity index
        network : str, optional
            Network table name (default: "baseline")
        """
        self.cursor.execute(
            """
            UPDATE """ + network + """ SET jaccard_index_common_references = %s 
            WHERE source_title = %s and target_title = %s
            """,
            (jaccard_index, source_title, target_title)
        )

        self.db_connection.commit()

    def add_reverse_hyperlink_nodes(self, node_pairs):
        """
        Batch insert multiple reverse hyperlink edges.
        
        Parameters:
        -----------
        node_pairs : list
            List of dicts with keys: source_id, target_id, source_title, target_title
        """
        for pair in node_pairs:
            self.cursor.execute("""
            INSERT INTO reverse_hyperlink_graph (source, target, source_title, target_title)
            VALUES (%s, %s, %s, %s)
            """, (pair["source_id"], pair["target_id"], pair["source_title"], pair["target_title"]))

        self.db_connection.commit()

    def add_reverse_hyperlink_node(self, pair):
        """
        Insert single reverse hyperlink edge.
        
        Parameters:
        -----------
        pair : dict
            Dict with keys: source_id, target_id, source_title, target_title
        """
        self.cursor.execute("""
        INSERT INTO reverse_hyperlink_graph (source, target, source_title, target_title)
        VALUES (%s, %s, %s, %s)
        """, (pair["source_id"], pair["target_id"], pair["source_title"], pair["target_title"]))

        self.db_connection.commit()

    def insert_to_user_article_edits(self, user_name, title, count):
        """
        Record user editing activity on article.
        
        Parameters:
        -----------
        user_name : str
            Wikipedia username
        title : str
            Article title
        count : int
            Number of edits by user on article
        """
        self.cursor.execute("""
            INSERT INTO user_article_edits (user_name, title, times_edited) VALUES (%s, %s, %s) 
        """, (user_name, title, count))

        self.db_connection.commit()

    def add_num_editors_to_article_descriptor(self, title, num_editors):
        """
        Update article with number of distinct editors.
        
        Parameters:
        -----------
        title : str
            Article title
        num_editors : int
            Number of distinct editors
        """
        self.cursor.execute("""
            UPDATE article_descriptor SET num_editors = %s WHERE title = %s
        """, (num_editors, title))
        self.db_connection.commit()

    def get_articles_with_n_editors(self, n):
        """
        Retrieve articles with at least n editors.
        
        Parameters:
        -----------
        n : int
            Minimum number of editors
            
        Returns:
        --------
        list
            Tuples of (page_id, title, num_editors)
        """
        self.cursor.execute("""
            select page_id, title, num_editors from article_descriptor where num_editors >= %s and page_id > 0
        """, (n,))

        return self.cursor.fetchall()

    def get_articles_less_than_n_editors(self, n):
        """
        Retrieve articles with fewer than n editors.
        
        Parameters:
        -----------
        n : int
            Maximum number of editors
            
        Returns:
        --------
        list
            Tuples of (page_id, title, num_editors)
        """
        self.cursor.execute("""
                    select page_id, title, num_editors from article_descriptor where num_editors < %s and page_id > 0
                """, (n,))

        return self.cursor.fetchall()

    def get_matched_keywords_and_phrases(self):
        """
        Retrieve keyword/phrase matching results.
        
        Returns:
        --------
        list
            Tuples of (exact_matches, fuzzy_matches)
        """
        self.cursor.execute("""
            select exact_matches, fuzzy_matches from matched_articles
        """)

        return self.cursor.fetchall()

    def get_all_articles_from_article_descriptor(self):
        """
        Retrieve all articles from descriptor table.
        
        Returns:
        --------
        list
            Tuples of (page_id, title) for all articles
        """
        self.cursor.execute("""
            select page_id, title from article_descriptor
        """)

        return self.cursor.fetchall()

    def set_average_reputation_score(self, page_id, avg_reputation_score, number_references_rep_score, num_distinct_reference_domains):
        """
        Update article with trustworthiness score and reference statistics.
        
        Parameters:
        -----------
        page_id : int
            Article page ID
        avg_reputation_score : float
            Average reputation score [0, 1]
        number_references_rep_score : int
            Count of references with reputation scores
        num_distinct_reference_domains : int
            Count of distinct reference domains
        """
        self.cursor.execute("""
            Update article_descriptor set avg_reputation_score = %s, number_references_rep_score = %s, num_distinct_reference_domains = %s where page_id = %s
        """, (float(avg_reputation_score), number_references_rep_score, num_distinct_reference_domains, page_id))

        self.db_connection.commit()

    def set_bot_user_anon_count(self, page_id, title, bot_count, user_count, anon_count):
        """
        Update article with editor type counts.
        
        Parameters:
        -----------
        page_id : int
            Article page ID
        title : str
            Article title
        bot_count : int
            Number of bot edits
        user_count : int
            Number of registered user edits
        anon_count : int
            Number of anonymous edits
        """
        self.cursor.execute("""
            UPDATE article_descriptor set bot_count = %s, user_count = %s, anon_count = %s where title = %s
        """, (bot_count, user_count, anon_count, title))
        self.db_connection.commit()

    def get_articles_with_empty_distinct_bot_user_anon_count(self):
        """
        Retrieve articles missing editor type counts.
        
        Returns:
        --------
        list
            Tuples of (page_id, title) for articles without editor counts
        """
        self.cursor.execute("""
            SELECT page_id, title from article_descriptor where anon_count is null and user_count is null and bot_count is null
        """)

        return self.cursor.fetchall()

    def get_articles_with_average_reference_reputation_score(self):
        """
        Retrieve articles with trustworthiness scores and editor breakdown.
        
        Returns:
        --------
        list
            Tuples with title, reputation score, and editor counts
        """
        self.cursor.execute("""
            Select title, avg_reputation_score, anon_count, bot_count, user_count, number_references_rep_score, user_count + anon_count + bot_count from article_descriptor where avg_reputation_score is not null
        """)

        return self.cursor.fetchall()

    def get_articles_with_trustworthiness_score(self):
        """
        Retrieve articles with trustworthiness and reference data.
        
        Returns:
        --------
        list
            Tuples of (title, avg_reputation_score, number_references_rep_score, num_editors)
        """
        self.cursor.execute("""
            select title, avg_reputation_score, number_references_rep_score, num_editors from article_descriptor
        """)

        return  self.cursor.fetchall()

    def get_editor_counts(self):
        """
        Retrieve editor type distribution for all articles.
        
        Returns:
        --------
        list
            Tuples with title, individual counts, total count, and reputation score
        """
        self.cursor.execute("""
            select title, bot_count, user_count, anon_count, bot_count+ user_count+ anon_count, avg_reputation_score from article_descriptor
        """)

        return  self.cursor.fetchall()

    def get_articles_with_empty_bot_counts(self):
        """
        Retrieve articles missing bot count details.
        
        Returns:
        --------
        list
            Tuples of (page_id, title, bot_count, total_count)
        """
        self.cursor.execute("""
            select page_id, title, bot_count, bot_count + user_count + anon_count from article_descriptor where cluebotng_count is null
        """)

        return self.cursor.fetchall()

    def set_article_descriptor_bot_counts(self, title, cluebotng_count, cluebot3_count, anomiebot_count, citationbot_count, sinebot_count, sdzerobot_count, xlinkbot_count, unique_bot_relation, absolute_bot_relation, absolute_anon_relation, total_revisions):
        """
        Update article with detailed bot type counts and relations.
        
        Parameters:
        -----------
        title : str
            Article title
        cluebotng_count : int
            ClueBot NG edit count
        cluebot3_count : int
            ClueBot 3 edit count
        anomiebot_count : int
            AnomieBOT edit count
        citationbot_count : int
            Citation bot edit count
        sinebot_count : int
            SineBot edit count
        sdzerobot_count : int
            SDZeroBot edit count
        xlinkbot_count : int
            XLinkBot edit count
        unique_bot_relation : float
            Proportion of edits from unique bots
        absolute_bot_relation : float
            Proportion of edits from any bot
        absolute_anon_relation : float
            Proportion of edits from anonymous users
        total_revisions : int
            Total revision count
        """
        self.cursor.execute("""
            update article_descriptor set
            cluebotng_count = %s,
            cluebot3_count = %s,
            anomiebot_count = %s,
            citationbot_count = %s,
            sinebot_count = %s,
            sdzerobot_count = %s,
            xlinkbot_count = %s,
            unique_bot_relation = %s,
            absolute_bot_relation = %s,
            absolute_anon_relation = %s,
            total_revisions = %s
            where title = %s
        """, (cluebotng_count, cluebot3_count, anomiebot_count, citationbot_count, sinebot_count, sdzerobot_count, xlinkbot_count, unique_bot_relation, absolute_bot_relation, absolute_anon_relation, total_revisions, title))

        self.db_connection.commit()

    def get_article_descriptor_bot_counts(self):
        """
        Retrieve all articles with bot count details.
        
        Returns:
        --------
        list
            Tuples with detailed bot count and relation metrics
        """
        self.cursor.execute("""
        select title, cluebotng_count, cluebot3_count, anomiebot_count, sinebot_count, sdzerobot_count, citationbot_count, xlinkbot_count, total_revisions, absolute_anon_relation, absolute_bot_relation, unique_bot_relation from article_descriptor where cluebot3_count is not null

        
        """)

        return self.cursor.fetchall()

    def set_article_length(self, title, length):
        """
        Update article with text length measurement.
        
        Parameters:
        -----------
        title : str
            Article title
        length : int
            Article text length (characters or words)
        """
        self.cursor.execute("""
            update article_descriptor set article_length = %s where title = %s
        """, (length, title))

        self.db_connection.commit()

    def get_articles_with_empty_article_length(self):
        """
        Retrieve articles missing length information.
        
        Returns:
        --------
        list
            Tuples of (page_id, title) for articles without length
        """
        self.cursor.execute("""
            select page_id, title from article_descriptor where article_length is null
        """)

        return self.cursor.fetchall()

    def get_columns_of_article_descriptor(self, columns):
        """
        Retrieve specified columns from article_descriptor table.
        
        Dynamically constructs query to fetch requested columns for all articles.
        
        Parameters:
        -----------
        columns : list
            List of column names to retrieve
            
        Returns:
        --------
        list
            Rows with specified columns
        """

        select_command = "select "

        for idx, column in enumerate(columns):
            if idx != 0:
                select_command += ", "
            select_command = select_command + column

        select_command += " from article_descriptor"

        self.cursor.execute(select_command)

        return self.cursor.fetchall()

    def get_articles_by_tw_and_total_revisions(self, score_lower, score_upper, revisions_lower, revisions_upper):
        """
        Retrieve articles filtered by trustworthiness and revision count ranges.
        
        Parameters:
        -----------
        score_lower : float
            Minimum reputation score
        score_upper : float
            Maximum reputation score
        revisions_lower : int
            Minimum revision count
        revisions_upper : int
            Maximum revision count
            
        Returns:
        --------
        list
            Tuples with bot relation, anon relation, references, and article length
        """
        self.cursor.execute("""
            select absolute_bot_relation, absolute_anon_relation, number_references_rep_score, article_length from article_descriptor where
            avg_reputation_score >= %s and avg_reputation_score < %s and
            article_length >= %s and article_length < %s
        """, (score_lower, score_upper, revisions_lower, revisions_upper))

        return self.cursor.fetchall()

    def get_articles_by_tw_and_article_length(self, score_lower, score_upper, length_lower, length_upper):
        """
        Retrieve articles filtered by trustworthiness and article length ranges.
        
        Parameters:
        -----------
        score_lower : float
            Minimum reputation score
        score_upper : float
            Maximum reputation score
        length_lower : int
            Minimum article length
        length_upper : int
            Maximum article length
            
        Returns:
        --------
        list
            Tuples with bot relation, anon relation, references, and revisions
        """
        self.cursor.execute("""
            select absolute_bot_relation, absolute_anon_relation, number_references_rep_score, total_revisions from article_descriptor where
            avg_reputation_score >= %s and avg_reputation_score < %s and
            article_length >= %s and article_length < %s
        """, (score_lower, score_upper, length_lower, length_upper))

        return self.cursor.fetchall()

    def insert_into_bot_count_table(self, title, bot_name, count):
        """
        Record bot edit count for an article.
        
        Parameters:
        -----------
        title : str
            Article title
        bot_name : str
            Name of the bot
        count : int
            Number of edits by bot
        """
        self.cursor.execute("""
            insert into top_20_bot_counts (title, bot_name, count) values (%s, %s, %s)
        """, (title, bot_name, count))

        self.db_connection.commit()

    def get_trustworthy_articles_by_bot(self, bot):
        """
        Retrieve trustworthy articles (reputation ≥ 0.6) edited by specific bot.
        
        Parameters:
        -----------
        bot : str
            Bot name
            
        Returns:
        --------
        list
            Tuples of (edit_count, title) for trustworthy articles edited by bot
        """
        self.cursor.execute("""
            SELECT
                COALESCE(tot_bots.count, 0) AS count,
                ad.title
            FROM
                public.article_descriptor ad
            LEFT JOIN
                top_20_bot_counts AS tot_bots
                ON ad.title = tot_bots.title AND tot_bots.bot_name = %s
            WHERE
                ad.avg_reputation_score >= 0.6;
        """, (bot,))

        return self.cursor.fetchall()

    def get_untrustworthy_articles_by_bot(self, bot):
        """
        Retrieve untrustworthy articles (reputation < 0.6) edited by specific bot.
        
        Parameters:
        -----------
        bot : str
            Bot name
            
        Returns:
        --------
        list
            Tuples of (edit_count, title) for untrustworthy articles edited by bot
        """
        self.cursor.execute("""
            SELECT
                COALESCE(tot_bots.count, 0) AS count,
                ad.title
            FROM
                public.article_descriptor ad
            LEFT JOIN
                top_20_bot_counts AS tot_bots
                ON ad.title = tot_bots.title AND tot_bots.bot_name = %s
            WHERE
                ad.avg_reputation_score < 0.6;
        """, (bot,))

        return self.cursor.fetchall()

    def get_trustworthiness_cluster(self):
        """
        Retrieve articles in "borderline" trustworthiness cluster (0.35-0.45).
        
        Also retrieves articles outside this range for comparison.
        
        Returns:
        --------
        tuple
            (cluster_articles, other_articles) - Lists of article data with descriptors
        """

        self.cursor.execute("""
            select page_id, title, avg_reputation_score, number_references_rep_score, anon_count, bot_count, user_count from article_descriptor where avg_reputation_score >= 0.35 and avg_reputation_score <= 0.45
        """)

        specified_cluster = self.cursor.fetchall()

        self.cursor.execute("""
            select page_id, title, avg_reputation_score, number_references_rep_score, anon_count, bot_count, user_count from article_descriptor where avg_reputation_score < 0.35 or avg_reputation_score > 0.45
        """)

        other_cluster = self.cursor.fetchall()
        return specified_cluster, other_cluster

    def get_trustworthiness_groups(self):
        """
        Retrieve articles grouped by trustworthiness (≥0.6 vs <0.6).
        
        Returns:
        --------
        tuple
            (trustworthy_articles, untrustworthy_articles) - Each is list of article metrics
        """
        self.cursor.execute("""
            Select total_references, num_distinct_reference_domains, bot_count, anon_count, user_count, total_revisions, article_length from article_descriptor where avg_reputation_score >= 0.6
        """)
        trustworthy_groups = self.cursor.fetchall()
        self.cursor.execute("""
                    Select total_references, num_distinct_reference_domains, bot_count, anon_count, user_count, total_revisions, article_length from article_descriptor where avg_reputation_score < 0.6
                """)

        untrustworthy_groups = self.cursor.fetchall()
        return trustworthy_groups, untrustworthy_groups

    def insert_into_domain_count_table(self, domain, cluster, non_cluster):
        """
        Insert or update domain occurrence counts in cluster analysis.
        
        Uses PostgreSQL UPSERT to increment counts if domain already exists.
        
        Parameters:
        -----------
        domain : str
            Reference domain/URL
        cluster : int
            Occurrence count in cluster articles
        non_cluster : int
            Occurrence count in non-cluster articles
        """
        self.cursor.execute("""
            INSERT INTO domain_occurances (domain, cluster_count, non_cluster_count)
            VALUES (%s, %s, %s)
            ON CONFLICT (domain)
            DO UPDATE SET
                cluster_count = domain_occurances.cluster_count + EXCLUDED.cluster_count,
                non_cluster_count = domain_occurances.non_cluster_count + EXCLUDED.non_cluster_count
            """, (domain, cluster, non_cluster))

        self.db_connection.commit()

    def get_domain_occurrences(self):
        """
        Retrieve domain occurrence statistics with trustworthiness scores.
        
        Joins domain occurrences with external trustworthiness data.
        
        Returns:
        --------
        list
            Tuples of (domain, cluster_count, non_cluster_count, trustworthiness_score)
        """
        self.cursor.execute("""
            select domain_occurances.domain, cluster_count, non_cluster_count, round(dinn.pc1::decimal, 4) as score from domain_occurances
                inner join public.dt_imputed_no_newsguard dinn on domain_occurances.domain = dinn.domain
        """)

        return self.cursor.fetchall()

    def updated_talk_page_revision_count(self, title, count):
        """
        Update article with talk page revision count.
        
        Parameters:
        -----------
        title : str
            Article title
        count : int
            Talk page revision count
        """

        self.cursor.execute("""
                    UPDATE article_descriptor SET talk_page_revision_count = %s WHERE title = %s
                """, (count, title))
        self.db_connection.commit()

    def get_citation_oabot_titles(self):
        """
        Retrieve articles grouped by trustworthiness with Citation bot and OAbot counts.
        
        Returns:
        --------
        tuple
            (trustworthy_articles, untrustworthy_articles) - Each contains title, revision,
            reference counts, and bot edit counts
        """
        self.cursor.execute("""
            SELECT
                td.title,
                td.total_revisions,
                td.total_references,
                -- more descriptor fields if needed
                COALESCE(MAX(CASE WHEN oc.bot_name = 'Citation bot' THEN oc.count END), 0) AS citation_count,
                COALESCE(MAX(CASE WHEN oc.bot_name = 'OAbot' THEN oc.count END), 0) AS oa_count
            FROM article_descriptor td
            LEFT JOIN top_20_bot_counts oc ON td.title = oc.title
            WHERE td.avg_reputation_score < 0.6
            GROUP BY td.title, td.total_revisions, td.total_references
        """)
        untrust = self.cursor.fetchall()

        self.cursor.execute("""
            SELECT
                td.title,
                td.total_revisions,
                td.total_references,
                -- more descriptor fields if needed
                COALESCE(MAX(CASE WHEN oc.bot_name = 'Citation bot' THEN oc.count END), 0) AS citation_count,
                COALESCE(MAX(CASE WHEN oc.bot_name = 'OAbot' THEN oc.count END), 0) AS oa_count
            FROM article_descriptor td
            LEFT JOIN top_20_bot_counts oc ON td.title = oc.title
            WHERE td.avg_reputation_score >= 0.6
            GROUP BY td.title, td.total_revisions, td.total_references
        """)
        trust = self.cursor.fetchall()

        return trust, untrust

    def get_all_bots_with_category(self):
        """
        Retrieve all bots that have not been categorized.
        
        Returns:
        --------
        list
            Bot records with null category field
        """
        self.cursor.execute("""
            select * from bot_classes where category is null
        """)

        return self.cursor.fetchall()

    def set_bot_class(self, bot_name, category):
        """
        Assign category to a bot.
        
        Parameters:
        -----------
        bot_name : str
            Name of the bot
        category : str
            Category classification
        """
        self.cursor.execute("""
            update bot_classes set category = %s where bot_name = %s
        """, (category, bot_name))

        self.db_connection.commit()

    def get_bot_category_counts(self):
        """
        Retrieve bot category statistics for trustworthy vs untrustworthy articles.
        
        Returns:
        --------
        tuple
            (trustworthy_counts, untrustworthy_counts) - Each grouped by bot category
        """
        self.cursor.execute("""
            SELECT
                t2.category,
                count(*) as total_count,
                sum(t3.total_revisions) as revision_count
            FROM
                top_20_bot_counts t1
            JOIN
                bot_classes t2 ON t1.bot_name = t2.bot_name
            JOIN
                article_descriptor t3 ON t1.title = t3.title
            WHERE
                t3.avg_reputation_score >= 0.6
            group by t2.category
        """)
        trust = self.cursor.fetchall()

        self.cursor.execute("""
            SELECT
                t2.category,
                count(*) as total_count,
                sum(t3.total_revisions) as revision_count
            FROM
                top_20_bot_counts t1
            JOIN
                bot_classes t2 ON t1.bot_name = t2.bot_name
            JOIN
                article_descriptor t3 ON t1.title = t3.title
            WHERE
                t3.avg_reputation_score < 0.6
            group by t2.category
        """)
        untrust = self.cursor.fetchall()
        return trust, untrust

    def get_domain_occurances_of_clulster(self):
        """
        Retrieve domains appearing in cluster articles.
        
        Returns:
        --------
        list
            Domain occurrence records with cluster_count > 0
        """
        self.cursor.execute("""
            select * from domain_occurances where cluster_count > 0
        """)

        return self.cursor.fetchall()

    def set_page_title(self, stored_title, true_title):
        """
        Update article with corrected Wikipedia page title.
        
        Parameters:
        -----------
        stored_title : str
            Title currently in database
        true_title : str
            Correct Wikipedia page title
        """
        self.cursor.execute("""
            update article_descriptor set page_title = %s where title = %s
        """, (true_title, stored_title))
        self.db_connection.commit()

    def get_invalid_articles(self):
        """
        Retrieve articles with missing page title information.
        
        Returns:
        --------
        list
            Article titles needing validation
        """
        self.cursor.execute("""
            select title from article_descriptor where not page_title
        """)

        return self.cursor.fetchall()

    def get_specific_data(self, columns):
        """
        Retrieve specified columns for articles with valid page titles.
        
        Parameters:
        -----------
        columns : str
            SQL column names (comma-separated) to retrieve
            
        Returns:
        --------
        list
            Rows with specified columns for valid articles
        """
        self.cursor.execute("""
                    select """+ columns +""" from article_descriptor where page_title
                """)

        return self.cursor.fetchall()
