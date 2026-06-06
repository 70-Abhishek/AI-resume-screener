"""
Text Preprocessing for Resume Screening
"""

import re
import spacy
from collections import Counter

# Load spaCy model (download first: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

class TextPreprocessor:
    def __init__(self):
        self.stop_words = nlp.Defaults.stop_words
        # Add custom stop words for resume screening
        self.custom_stops = {'resume', 'cv', 'curriculum', 'vitae', 'page', 'email', 
                             'phone', 'address', 'candidate', 'experience', 'year'}
        self.stop_words.update(self.custom_stops)
    
    def clean_text(self, text):
        """Basic text cleaning"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        # Remove numbers (optional - keep if years matter)
        # text = re.sub(r'\d+', '', text)
        return text
    
    def preprocess(self, text):
        """Full preprocessing pipeline"""
        # Clean
        text = self.clean_text(text)
        
        # Process with spaCy
        doc = nlp(text)
        
        # Lemmatize and remove stop words
        tokens = []
        for token in doc:
            if (not token.is_stop and 
                not token.is_punct and 
                len(token.text) > 2 and
                token.text not in self.stop_words):
                tokens.append(token.lemma_)
        
        return ' '.join(tokens)
    
    def extract_skills(self, text, skill_set=None):
        """Extract skills from text using keyword matching"""
        if skill_set is None:
            # Default skill set (you can expand this)
            skill_set = {
                'python', 'java', 'javascript', 'sql', 'nosql', 'mongodb', 'postgresql',
                'machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow',
                'pytorch', 'scikit-learn', 'pandas', 'numpy', 'react', 'angular', 'node.js',
                'django', 'flask', 'spring', 'aws', 'azure', 'gcp', 'docker', 'kubernetes',
                'git', 'jenkins', 'ci/cd', 'agile', 'scrum', 'leadership', 'communication',
                'project management', 'data analysis', 'statistics', 'excel', 'tableau',
                'power bi', 'data visualization', 'html', 'css', 'rest api', 'graphql'
            }
        
        text_lower = text.lower()
        found_skills = []
        
        for skill in skill_set:
            if skill in text_lower:
                found_skills.append(skill)
        
        return found_skills
    
    def extract_experience_years(self, text):
        """Extract years of experience from text"""
        patterns = [
            r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*experience',
            r'experience\s*(?:of)?\s*(\d+)\+?\s*(?:years?|yrs?)',
            r'(\d+)\+?\s*(?:years?|yrs?)\s+experience'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                return int(match.group(1))
        return 0
    
    def extract_education(self, text):
        """Extract education information"""
        education_keywords = ['bachelor', 'master', 'phd', 'bs', 'ms', 'mba', 'btech', 
                              'mtech', 'degree', 'university', 'college']
        
        sentences = re.split(r'[.!?]+', text)
        education_entries = []
        
        for sent in sentences:
            sent_lower = sent.lower()
            if any(keyword in sent_lower for keyword in education_keywords):
                education_entries.append(sent.strip())
        
        return education_entries