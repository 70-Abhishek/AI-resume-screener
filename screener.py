"""
Core Resume Screening Logic
"""

# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# import pandas as pd
# from extractor import ResumeExtractor
# from preprocessor import TextPreprocessor

# class ResumeScreener:
#     def __init__(self):
#         # Load the sentence transformer model
#         self.model = SentenceTransformer('all-MiniLM-L6-v2')
#         self.extractor = ResumeExtractor()
#         self.preprocessor = TextPreprocessor()
        
#     def process_resume(self, file_bytes, file_type, filename):
#         """Extract and preprocess a resume"""
#         # Extract text
#         text = self.extractor.extract(file_bytes, file_type)
#         if not text:
#             return None
        
#         # Preprocess
#         processed_text = self.preprocessor.preprocess(text)
        
#         # Extract metadata
#         skills = self.preprocessor.extract_skills(text)
#         experience_years = self.preprocessor.extract_experience_years(text)
#         education = self.preprocessor.extract_education(text)
        
#         return {
#             'filename': filename,
#             'raw_text': text,
#             'processed_text': processed_text,
#             'skills': skills,
#             'experience_years': experience_years,
#             'education': education
#         }
    
#     def screen_resumes(self, job_description, resumes_data):
#         """
#         Screen multiple resumes against a job description
        
#         Args:
#             job_description (str): Job description text
#             resumes_data (list): List of resume dictionaries from process_resume()
        
#         Returns:
#             pd.DataFrame: Ranked results with scores and details
#         """
#         if not resumes_data:
#             return pd.DataFrame()
        
#         # Preprocess job description
#         processed_jd = self.preprocessor.preprocess(job_description)
#         jd_skills = self.preprocessor.extract_skills(job_description)
        
#         # Generate embeddings for all texts
#         all_texts = [processed_jd] + [r['processed_text'] for r in resumes_data if r]
#         embeddings = self.model.encode(all_texts, convert_to_tensor=False)
        
#         # Calculate similarities
#         jd_embedding = embeddings[0].reshape(1, -1)
#         resume_embeddings = embeddings[1:]
        
#         similarities = cosine_similarity(jd_embedding, resume_embeddings)[0]
        
#         # Build results
#         results = []
#         for i, resume in enumerate(resumes_data):
#             if not resume:
#                 continue
                
#             # Calculate skill match score
#             common_skills = set(jd_skills) & set(resume['skills'])
#             skill_match_score = len(common_skills) / len(jd_skills) if jd_skills else 0
            
#             # Combined score (70% semantic, 30% skill match)
#             semantic_score = similarities[i]
#             total_score = (semantic_score * 0.7) + (skill_match_score * 0.3)
            
#             # Find missing skills
#             missing_skills = list(set(jd_skills) - set(resume['skills']))
            
#             results.append({
#                 'Rank': i + 1,
#                 'Candidate': resume['filename'],
#                 'Match Score': f"{total_score:.2%}",
#                 'Semantic Score': f"{semantic_score:.2%}",
#                 'Skills Match': f"{skill_match_score:.2%}",
#                 'Experience (years)': resume['experience_years'],
#                 'Matching Skills': ', '.join(common_skills[:5]) if common_skills else 'None',
#                 'Missing Key Skills': ', '.join(missing_skills[:5]) if missing_skills else 'None',
#                 'Education': resume['education'][0][:50] if resume['education'] else 'Not specified',
#                 'Raw Score': total_score
#             })
        
#         # Sort by score
#         results_df = pd.DataFrame(results)
#         results_df = results_df.sort_values('Raw Score', ascending=False)
#         results_df['Rank'] = range(1, len(results_df) + 1)
#         results_df = results_df.drop('Raw Score', axis=1)
        
#         return results_df
    
#     def get_detailed_analysis(self, job_description, resume_data):
#         """Get detailed analysis for a single resume"""
#         processed_jd = self.preprocessor.preprocess(job_description)
#         jd_skills = self.preprocessor.extract_skills(job_description)
        
#         # Calculate scores
#         jd_embedding = self.model.encode([processed_jd])
#         resume_embedding = self.model.encode([resume_data['processed_text']])
#         semantic_score = cosine_similarity(jd_embedding, resume_embedding)[0][0]
        
#         common_skills = set(jd_skills) & set(resume_data['skills'])
#         skill_match_score = len(common_skills) / len(jd_skills) if jd_skills else 0
#         missing_skills = list(set(jd_skills) - set(resume_data['skills']))
        
#         # Extract top matching sentences
#         jd_sentences = job_description.split('.')
#         resume_sentences = resume_data['raw_text'].split('.')
        
#         # Simple matching (you can enhance this)
#         matching_sentences = []
#         for jd_sent in jd_sentences[:5]:
#             for resume_sent in resume_sentences:
#                 if any(word in resume_sent.lower() for word in jd_sent.lower().split()[:3]):
#                     matching_sentences.append(resume_sent.strip())
#                     break
        
#         return {
#             'semantic_score': semantic_score,
#             'skill_match_score': skill_match_score,
#             'total_score': (semantic_score * 0.7) + (skill_match_score * 0.3),
#             'matching_skills': list(common_skills),
#             'missing_skills': missing_skills,
#             'top_matching_sentences': matching_sentences[:3]
#         }



# -------------------------------------------------------------------------------------

"""
Core Resume Screening Logic
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
from extractor import ResumeExtractor
from preprocessor import TextPreprocessor

class ResumeScreener:
    def __init__(self):
        # Load the sentence transformer model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.extractor = ResumeExtractor()
        self.preprocessor = TextPreprocessor()
        
    def process_resume(self, file_bytes, file_type, filename):
        """Extract and preprocess a resume"""
        # Extract text
        text = self.extractor.extract(file_bytes, file_type)
        if not text:
            return None
        
        # Preprocess
        processed_text = self.preprocessor.preprocess(text)
        
        # Extract metadata
        skills = self.preprocessor.extract_skills(text)
        experience_years = self.preprocessor.extract_experience_years(text)
        education = self.preprocessor.extract_education(text)
        
        return {
            'filename': filename,
            'raw_text': text,
            'processed_text': processed_text,
            'skills': skills,  # This is a list now
            'experience_years': experience_years,
            'education': education
        }
    
    def screen_resumes(self, job_description, resumes_data):
        """
        Screen multiple resumes against a job description
        
        Args:
            job_description (str): Job description text
            resumes_data (list): List of resume dictionaries from process_resume()
        
        Returns:
            pd.DataFrame: Ranked results with scores and details
        """
        if not resumes_data:
            return pd.DataFrame()
        
        # Preprocess job description
        processed_jd = self.preprocessor.preprocess(job_description)
        jd_skills = self.preprocessor.extract_skills(job_description)
        
        # Convert to list if it's a set (for safety)
        if isinstance(jd_skills, set):
            jd_skills = list(jd_skills)
        
        # Generate embeddings for all texts
        all_texts = [processed_jd] + [r['processed_text'] for r in resumes_data if r]
        embeddings = self.model.encode(all_texts, convert_to_tensor=False)
        
        # Calculate similarities
        jd_embedding = embeddings[0].reshape(1, -1)
        resume_embeddings = embeddings[1:]
        
        similarities = cosine_similarity(jd_embedding, resume_embeddings)[0]
        
        # Build results
        results = []
        for i, resume in enumerate(resumes_data):
            if not resume:
                continue
            
            # Convert skills to list if it's a set
            resume_skills = resume['skills']
            if isinstance(resume_skills, set):
                resume_skills = list(resume_skills)
            
            # Calculate skill match score
            common_skills = set(jd_skills) & set(resume_skills)
            skill_match_score = len(common_skills) / len(jd_skills) if jd_skills else 0
            
            # Combined score (70% semantic, 30% skill match)
            semantic_score = similarities[i]
            total_score = (semantic_score * 0.7) + (skill_match_score * 0.3)
            
            # Find missing skills
            missing_skills = list(set(jd_skills) - set(resume_skills))
            
            # Convert common_skills set to list for slicing
            common_skills_list = list(common_skills)
            missing_skills_list = list(missing_skills)
            
            # Get first 5 skills for display
            matching_skills_display = ', '.join(common_skills_list[:5]) if common_skills_list else 'None'
            missing_skills_display = ', '.join(missing_skills_list[:5]) if missing_skills_list else 'None'
            
            # Get first education entry safely
            education_display = 'Not specified'
            if resume['education'] and len(resume['education']) > 0:
                education_display = resume['education'][0][:50]
            
            results.append({
                'Rank': i + 1,
                'Candidate': resume['filename'],
                'Match Score': f"{total_score:.2%}",
                'Semantic Score': f"{semantic_score:.2%}",
                'Skills Match': f"{skill_match_score:.2%}",
                'Experience (years)': resume['experience_years'],
                'Matching Skills': matching_skills_display,
                'Missing Key Skills': missing_skills_display,
                'Education': education_display,
                'Raw Score': total_score
            })
        
        # Sort by score
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            results_df = results_df.sort_values('Raw Score', ascending=False)
            results_df['Rank'] = range(1, len(results_df) + 1)
            results_df = results_df.drop('Raw Score', axis=1)
        
        return results_df
    
    def get_detailed_analysis(self, job_description, resume_data):
        """Get detailed analysis for a single resume"""
        processed_jd = self.preprocessor.preprocess(job_description)
        jd_skills = self.preprocessor.extract_skills(job_description)
        
        # Convert to list if it's a set
        if isinstance(jd_skills, set):
            jd_skills = list(jd_skills)
        
        # Get resume skills
        resume_skills = resume_data['skills']
        if isinstance(resume_skills, set):
            resume_skills = list(resume_skills)
        
        # Calculate scores
        jd_embedding = self.model.encode([processed_jd])
        resume_embedding = self.model.encode([resume_data['processed_text']])
        semantic_score = cosine_similarity(jd_embedding, resume_embedding)[0][0]
        
        common_skills = set(jd_skills) & set(resume_skills)
        skill_match_score = len(common_skills) / len(jd_skills) if jd_skills else 0
        missing_skills = list(set(jd_skills) - set(resume_skills))
        
        # Extract top matching sentences
        jd_sentences = job_description.split('.')
        resume_sentences = resume_data['raw_text'].split('.')
        
        # Simple matching (you can enhance this)
        matching_sentences = []
        for jd_sent in jd_sentences[:5]:
            jd_words = set(jd_sent.lower().split()[:5])
            for resume_sent in resume_sentences:
                resume_words = set(resume_sent.lower().split())
                if jd_words & resume_words:  # If any word matches
                    matching_sentences.append(resume_sent.strip())
                    break
        
        return {
            'semantic_score': float(semantic_score),
            'skill_match_score': float(skill_match_score),
            'total_score': float((semantic_score * 0.7) + (skill_match_score * 0.3)),
            'matching_skills': list(common_skills),
            'missing_skills': missing_skills,
            'top_matching_sentences': matching_sentences[:3]
        }