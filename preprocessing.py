"""
Preprocessing Module for IR System
Step 1: Tokenization, Stopword Removal, and Stemming

This module handles all text preprocessing tasks:
- Tokenization: Extract words from text using NLTK
- Lowercasing: Normalize text to lowercase
- Stopword removal: Filter common words
- Stemming: Reduce words to root forms using Porter Stemmer
- Token filtering: Remove short tokens and numbers
"""
import nltk # type: ignore
import os
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import re
from typing import List, Set



class Preprocessor:
    """
    Preprocessing component for IR system
    Handles tokenization, stopword removal, and stemming using NLTK
    """
    
    def __init__(self, use_stemming=True, use_stopwords=True, min_token_length=3):
        """
        Initialize preprocessor
        
        Args:
            use_stemming: Whether to apply Porter stemming
            use_stopwords: Whether to filter stopwords
            min_token_length: Minimum length for tokens to keep
        """
        self.use_stemming = use_stemming
        self.use_stopwords = use_stopwords
        self.min_token_length = min_token_length
        self.stemmer = PorterStemmer()
       
        
        # Load stopwords
        self.stopwords = self._load_stopwords() if use_stopwords else set()
        
        # Track vocabulary
        self.vocabulary = set()
    
    def _load_stopwords(self) -> Set[str]:
        """
        Load stopwords from the provided HTML file
        
        The stopwords are stored in List_of_Stopwords.html file
        in a <pre> tag, with one stopword per line.
        
        Returns:
            Set of stopword strings
        """
        # Path to the stopwords file
        stopwords_file = os.path.join(os.path.dirname(__file__), "List of Stopwords.html")
        
        with open(stopwords_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # Extract stopwords from <pre> tag in HTML
            match = re.search(r'<pre>(.*?)</pre>', content, re.DOTALL)
            if match:
                stopwords_text = match.group(1).strip()
                stopwords = set(stopwords_text.split('\n'))
                print(f"Loaded {len(stopwords)} stopwords from: {stopwords_file}")
                return stopwords
            else:
                raise ValueError(f"Could not find <pre> tag in {stopwords_file}")
    
    def _tokenize_nltk(self, text: str) -> List[str]:
        """
        Tokenize text using NLTK's word_tokenize
        
        Args:
            text: Input text string
            
        Returns:
            List of token strings
        """
        # Convert to lowercase
        text = text.lower()
        
        # Use NLTK tokenizer
        tokens = word_tokenize(text)
        
        # Keep only alphabetic tokens
        tokens = [token for token in tokens if token.isalpha()]
        
        return tokens
  
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        
        Uses NLTK's word_tokenize if available, otherwise falls back to regex
        
        Args:
            text: Input text string
            
        Returns:
            List of token strings
        """
        text = text.lower()
        # words only, removes punctuation & numbers automatically
        return re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    
    
    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered list of tokens
        """
        if not self.use_stopwords:
            return tokens
        
        # Filter out stopwords using set membership (O(1) lookup)
        return [token for token in tokens if token not in self.stopwords]
    
    def _porter_stem(self, word: str) -> str:
        """
        Apply Porter Stemming using NLTK's PorterStemmer
        
        Args:
            word: Input word
            
        Returns:
            Stemmed word
        """
        if not self.use_stemming or self.stemmer is None:
            return word
        
        return self.stemmer.stem(word)
    
    def _simple_stem(self, word: str) -> str:
        """
        Apply simple suffix-based stemming (fallback when NLTK not available)
        
        Args:
            word: Input word
            
        Returns:
            Stemmed word
        """
        if not self.use_stemming:
            return word
        
        # Define suffixes in order of preference (longer first)
        # civilization -> civiliz # action -> ac # running -> runn # played -> play # fastest -> fast # faster -> fast
        # quickly -> quick # boxes -> box # cats -> cat
        suffixes = [
            'ation',  
            'tion',   
            'ing',    
            'ed',     
            'est',    
            'er',     
            'ly',     
            'es',     
            's'       
        ]
        
        # Try to remove each suffix
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        
        return word
    
    def _stem_word(self, word: str) -> str:
        """
        Apply stemming to a word
        
        Uses Porter Stemmer if available, otherwise simple stemming
        
        Args:
            word: Input word
            
        Returns:
            Stemmed word
        """
        return self._porter_stem(word)
        # if NLTK_AVAILABLE and self.stemmer:
        #     return self._porter_stem(word)
        # else:
        #     return self._simple_stem(word)
    
    def _apply_stemming(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to all tokens
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of stemmed tokens
        """
        return [self._stem_word(token) for token in tokens]
    
    def _filter_short_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove tokens shorter than minimum length
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered list of tokens
        """
        return [token for token in tokens if len(token) >= self.min_token_length]
    
    def preprocess(self, text: str) -> List[str]:
        """
        Main preprocessing pipeline
        
        Complete preprocessing steps:
        1. Tokenization (NLTK word_tokenize or regex fallback)
        2. Filter short tokens
        3. Remove stopwords
        4. Apply stemming (Porter Stemmer or simple stemming)
        5. Update vocabulary
        
        Args:
            text: Input text string (e.g., document or query)
            
        Returns:
            List of preprocessed tokens
        """
        # Step 1: Tokenize
        tokens = self._tokenize(text)
        
        # Step 2: Filter short tokens
        tokens = self._filter_short_tokens(tokens)
        
        # Step 3: Remove stopwords
        tokens = self._remove_stopwords(tokens)
        
        # Step 4: Apply stemming
        tokens = self._apply_stemming(tokens)
        
        # Step 5: Update vocabulary
        self.vocabulary.update(tokens)
        
        return tokens
    
    def preprocess_document(self, title: str, text: str) -> List[str]:
        """
        Preprocess a document (title + text)
        
        Args:
            title: Document title
            text: Document body text
            
        Returns:
            List of preprocessed tokens
        """
        # Combine title and text
        full_text = title + ' ' + text
        
        # Apply preprocessing
        return self.preprocess(full_text)
    
    def preprocess_query(self, query: str) -> List[str]:
        """
        Preprocess a query
        
        Args:
            query: Query text
            
        Returns:
            List of preprocessed tokens
        """
        return self.preprocess(query)
    
    def get_vocabulary(self) -> Set[str]:
        """
        Get the vocabulary (all unique terms seen)
        
        Returns:
            Set of unique terms
        """
        return self.vocabulary
    
    def get_vocabulary_size(self) -> int:
        """
        Get vocabulary size
        
        Returns:
            Number of unique terms
        """
        return len(self.vocabulary)
    
    def get_vocabulary_sample(self, n: int = 100) -> List[str]:
        """
        Get a sorted sample of n terms from vocabulary
        
        Args:
            n: Number of terms to return
            
        Returns:
            Sorted list of terms
        """
        return sorted(list(self.vocabulary))[:n]
    
    def print_statistics(self):
        """Print preprocessing statistics"""
        print("="*60)
        print("PREPROCESSING STATISTICS")
        print("="*60)
        
        print(f"Stemmer: Porter Stemmer (NLTK)")
         
        # print(f"NLTK available: {NLTK_AVAILABLE}")
        # if NLTK_AVAILABLE and self.use_stemming:
        #     print(f"Stemmer: Porter Stemmer (NLTK)")
        # elif self.use_stemming:
        #     print(f"Stemmer: Simple suffix-based stemmer (fallback)")
        # else:
        #     print(f"Stemmer: None")
          
        print(f"Tokenizer: {'NLTK word_tokenize' if True else 'Regex-based'}")  
        #print(f"Tokenizer: {'NLTK word_tokenize' if NLTK_AVAILABLE else 'Regex-based'}")
        print(f"Stopword removal enabled: {self.use_stopwords}")
        print(f"Number of stopwords: {len(self.stopwords)}")
        print(f"Minimum token length: {self.min_token_length}")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print("="*60)


def demo():
    """Demonstration of preprocessing functionality"""
    print("\n" + "="*60)
    print("PREPROCESSING MODULE DEMONSTRATION")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = Preprocessor(use_stemming=True, use_stopwords=True, min_token_length=3)
    
    # Sample document
    sample_doc = """
    The rapid development of machine learning techniques has revolutionized 
    information retrieval systems. Modern approaches utilizing deep learning 
    and neural networks are achieving unprecedented performance on various 
    benchmarks. However, traditional methods like BM25 and TF-IDF still 
    provide strong baselines for many applications. Running tests showed 
    significant improvements in retrieval accuracy.
    """
    
    # Process document
    print("\nOriginal text:")
    print(sample_doc.strip())
    print("\nProcessed tokens:")
    tokens = preprocessor.preprocess(sample_doc)
    print(tokens)
    print(f"\nNumber of tokens: {len(tokens)}")
    
    # Sample query
    sample_query = "information retrieval using machine learning"
    print("\n" + "="*60)
    print("Query processing:")
    print(f"Original query: {sample_query}")
    query_tokens = preprocessor.preprocess_query(sample_query)
    print(f"Processed query: {query_tokens}")
    
    print("\n" + "="*60)
    print("Porter Stemmer Examples:")
    print("="*60)
    test_words = ['running', 'runs', 'ran', 'runner', 
                     'computational', 'computed', 'computing',
                     'retrieval', 'retrieve', 'retrieved',
                     'classification', 'classified', 'classify']
    stemmer = PorterStemmer()
    for word in test_words:
            stemmed = stemmer.stem(word)
            print(f"{word:20} -> {stemmed}")
            
    # Show stemming examples
    # if NLTK_AVAILABLE:
    #     print("\n" + "="*60)
    #     print("Porter Stemmer Examples:")
    #     print("="*60)
    #     test_words = ['running', 'runs', 'ran', 'runner', 
    #                  'computational', 'computed', 'computing',
    #                  'retrieval', 'retrieve', 'retrieved',
    #                  'classification', 'classified', 'classify']
    #     stemmer = PorterStemmer()
    #     for word in test_words:
    #         stemmed = stemmer.stem(word)
    #         print(f"{word:20} -> {stemmed}")
    
    # Print statistics
    print()
    preprocessor.print_statistics()
    
    # Show vocabulary sample
    vocab_sample = preprocessor.get_vocabulary_sample(20)
    print(f"\nVocabulary sample (first 20 terms):")
    print(", ".join(vocab_sample))


if __name__ == "__main__":
    demo()
