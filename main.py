import asyncio
import os
import re
import time
import json
import hashlib
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from difflib import SequenceMatcher
from urllib.parse import urlparse, urljoin

import httpx
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# Setup NLTK tokenizers & taggers
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')

from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
class EnhancedCitationSystem:
    def __init__(self):
        print("Initializing Enhanced Citation System...")
        self.model = self._load_semantic_model()
        self.processed_sources = {}
        self.citation_cache = {}

    def _load_semantic_model(self):
        try:
            print("Loading semantic similarity model (all-MiniLM-L6-v2)...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            print("\n Model loaded successfully!")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def preprocess_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'[^\w\s.,;:!?\-\(\)]', '', text)
        text = re.sub(r'[""]', '"', text)
        text = re.sub(r"['']", "'", text)
        return text

    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        words = word_tokenize(text.lower())
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'this', 'that', 'these', 'those'}
        keywords = [w for w in words if len(w) > 3 and w not in stop_words and w.isalpha()]
        from collections import Counter
        word_freq = Counter(keywords)
        return [word for word, _ in word_freq.most_common(top_k)]

    def generate_search_queries(self, paragraph: str) -> List[str]:
        sentences = sent_tokenize(paragraph)
        queries = []
        if sentences:
            queries.append(self.preprocess_text(sentences[0]))

        keywords = self.extract_keywords(paragraph)
        if len(keywords) >= 3:
            queries.append(" ".join(keywords[:5]))

        words = word_tokenize(paragraph)
        pos_tags = nltk.pos_tag(words) if hasattr(nltk, 'pos_tag') else []
        noun_phrases = []
        current_phrase = []

        for word, pos in pos_tags:
            if pos.startswith('N') or pos.startswith('J'):
                current_phrase.append(word)
            else:
                if len(current_phrase) >= 2:
                    noun_phrases.append(" ".join(current_phrase))
                current_phrase = []

        if noun_phrases:
            queries.append(" ".join(noun_phrases[:3]))

        return queries[:3]

    async def search_semantic_scholar(self, client: httpx.AsyncClient, query: str, top_k: int = 10) -> List[Dict]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            'query': query,
            'limit': top_k,
            'fields': 'title,authors,year,venue,url,abstract,citationCount,influentialCitationCount,fieldsOfStudy'
        }
        try:
            print(f"\n Searching Semantic Scholar: '{query[:50]}...'")
            resp = await client.get(url, params=params, timeout=20.0)
            resp.raise_for_status()
            data = resp.json()

            if "data" not in data or not data["data"]:
                return []

            results = []
            for paper in data["data"]:
                authors = []
                if paper.get("authors"):
                    for author in paper["authors"][:5]:
                        name = author.get("name", "Unknown")
                        if name != "Unknown":
                            authors.append(name)

                author_str = ", ".join(authors) if authors else "Unknown Authors"
                if len(authors) > 5:
                    author_str += " et al."

                paper_text = f"{paper.get('title', '')} {paper.get('abstract', '')}"
                relevance = self._calculate_relevance(query, paper_text)

                result = {
                    "type": "academic",
                    "source": "Semantic Scholar",
                    "title": paper.get("title", "Unknown Title"),
                    "authors": author_str,
                    "year": str(paper.get("year", "n.d.")),
                    "venue": paper.get("venue", "Unknown Venue"),
                    "url": paper.get("url", ""),
                    "abstract": paper.get("abstract", ""),
                    "citation_count": paper.get("citationCount", 0),
                    "influential_citations": paper.get("influentialCitationCount", 0),
                    "fields": paper.get("fieldsOfStudy", []),
                    "relevance_score": relevance,
                    "source_hash": self._generate_hash(paper.get("title", "") + author_str)
                }
                results.append(result)

            print(f"\n Found {len(results)} Semantic Scholar papers")
            return results
        except Exception as e:
            print(f"Semantic Scholar API error: {e}")
            return []

    async def search_crossref(self, client: httpx.AsyncClient, query: str, top_k: int = 10) -> List[Dict]:
        url = "https://api.crossref.org/works"
        params = {
            'query': query,
            'rows': top_k,
            'sort': 'relevance',
            'filter': 'type:journal-article'
        }
        try:
            print(f"\n Searching CrossRef: '{query[:50]}...'")
            resp = await client.get(url, params=params, timeout=20.0)
            resp.raise_for_status()
            data = resp.json()

            items = data.get("message", {}).get("items", [])
            if not items:
                return []

            results = []
            for item in items:
                authors = []
                if item.get("author"):
                    for author in item["author"][:5]:
                        name_parts = []
                        if author.get("given"):
                            name_parts.append(author["given"])
                        if author.get("family"):
                            name_parts.append(author["family"])
                        if name_parts:
                            authors.append(" ".join(name_parts))

                author_str = ", ".join(authors) if authors else "Unknown Authors"
                if len(item.get("author", [])) > 5:
                    author_str += " et al."

                year = self._extract_year_from_crossref(item)
                title = self._extract_title_from_crossref(item)
                venue = self._extract_venue_from_crossref(item)

                paper_text = f"{title} {venue}"
                relevance = self._calculate_relevance(query, paper_text)

                result = {
                    "type": "academic",
                    "source": "CrossRef",
                    "title": title,
                    "authors": author_str,
                    "year": year,
                    "venue": venue,
                    "url": item.get("URL", ""),
                    "doi": item.get("DOI", ""),
                    "citation_count": item.get("is-referenced-by-count", 0),
                    "relevance_score": relevance,
                    "source_hash": self._generate_hash(title + author_str)
                }
                results.append(result)

            print(f"\n Found {len(results)} CrossRef papers")
            return results
        except Exception as e:
            print(f"CrossRef API error: {e}")
            return []

    async def search_arxiv(self, client: httpx.AsyncClient, query: str, top_k: int = 10) -> List[Dict]:
        url = "http://export.arxiv.org/api/query"
        params = {
            'search_query': f'all:{query}',
            'start': 0,
            'max_results': top_k,
            'sortBy': 'relevance',
            'sortOrder': 'descending'
        }
        try:
            print(f"Searching arXiv: '{query[:50]}...'")
            resp = await client.get(url, params=params, timeout=20.0)
            resp.raise_for_status()

            soup = BeautifulSoup(resp.text, 'xml')
            entries = soup.find_all('entry')

            if not entries:
                return []

            results = []
            for entry in entries:
                title_tag = entry.find('title')
                title = title_tag.text.strip().replace('\n', ' ') if title_tag else "Unknown Title"

                authors = []
                author_tags = entry.find_all('author')
                for author_tag in author_tags[:5]:
                    name_tag = author_tag.find('name')
                    if name_tag:
                        authors.append(name_tag.text.strip())

                author_str = ", ".join(authors) if authors else "Unknown Authors"
                if len(author_tags) > 5:
                    author_str += " et al."

                id_tag = entry.find('id')
                url_val = id_tag.text.strip() if id_tag else ""

                published_tag = entry.find('published')
                year = published_tag.text[:4] if published_tag else str(datetime.now().year)

                summary_tag = entry.find('summary')
                abstract = summary_tag.text.strip().replace('\n', ' ') if summary_tag else ""

                categories = []
                category_tags = entry.find_all('category')
                for cat_tag in category_tags:
                    if cat_tag.get('term'):
                        categories.append(cat_tag['term'])

                paper_text = f"{title} {abstract}"
                relevance = self._calculate_relevance(query, paper_text)

                result = {
                    "type": "academic",
                    "source": "arXiv",
                    "title": title,
                    "authors": author_str,
                    "year": year,
                    "venue": "arXiv preprint",
                    "url": url_val,
                    "abstract": abstract,
                    "categories": categories,
                    "relevance_score": relevance,
                    "source_hash": self._generate_hash(title + author_str)
                }
                results.append(result)

            print(f"Found {len(results)} arXiv papers")
            return results
        except Exception as e:
            print(f"arXiv API error: {e}")
            return []

    async def search_web_fallback(self, client: httpx.AsyncClient, query: str, paragraph: str, top_k: int = 5) -> List[Dict]:
        print(f"\n Initiating web search fallback")
        web_urls = await self._search_web_urls(client, query, top_k * 2)

        if not web_urls:
            return []

        # Scrape metadata from multiple pages concurrently
        tasks = [self._extract_web_metadata(client, url) for url in web_urls]
        metadata_results = await asyncio.gather(*tasks, return_exceptions=True)

        web_sources = []
        para_emb = self.model.encode(paragraph, convert_to_tensor=True)

        for metadata in metadata_results:
            if not metadata or isinstance(metadata, Exception):
                continue
            try:
                source_text = f"{metadata['title']} {metadata.get('description', '')} {metadata['content']}"
                source_emb = self.model.encode(source_text, convert_to_tensor=True)
                relevance_score = util.cos_sim(para_emb, source_emb).item()

                metadata['relevance_score'] = relevance_score
                metadata['source_hash'] = self._generate_hash(metadata['title'] + metadata['url'])
                web_sources.append(metadata)

                print(f"Relevance {relevance_score:.3f}: {metadata['title'][:60]}...")
            except Exception as e:
                print(f"Error computing relevance for {metadata.get('url')}: {e}")
                continue

        web_sources.sort(key=lambda x: x['relevance_score'], reverse=True)
        return web_sources[:top_k]

    async def _search_web_urls(self, client: httpx.AsyncClient, query: str, top_k: int = 10) -> List[str]:
        search_urls = []
        try:
            search_url = "https://html.duckduckgo.com/html/"
            params = {'q': query}
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }

            print(f"Searching web for: '{query}'")
            resp = await client.get(search_url, params=params, headers=headers, timeout=15.0)
            resp.raise_for_status()

            soup = BeautifulSoup(resp.text, 'html.parser')
            result_links = soup.find_all('a', {'class': 'result__url'})
            for link in result_links[:top_k]:
                href = link.get('href')
                if href and href.startswith('http'):
                    search_urls.append(href)

            if not search_urls:
                all_links = soup.find_all('a', href=True)
                for link in all_links:
                    href = link.get('href')
                    if href and href.startswith('http') and 'duckduckgo' not in href:
                        search_urls.append(href)
                        if len(search_urls) >= top_k:
                            break

            print(f"Found {len(search_urls)} web URLs")
            return search_urls[:top_k]
        except Exception as e:
            print(f"Web search error: {e}")
            return []

    async def _extract_web_metadata(self, client: httpx.AsyncClient, url: str) -> Optional[Dict]:
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }

            response = await client.get(url, timeout=15.0, headers=headers, follow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            title = self._extract_web_title(soup)
            domain = urlparse(url).netloc.replace("www.", "")
            publisher = self._extract_web_publisher(soup, domain)
            pub_date, year = self._extract_web_date(soup)
            content_text = self._extract_web_content(soup)
            description = self._extract_web_description(soup)

            metadata = {
                "type": "web",
                "source": "Web Search",
                "title": title,
                "publisher": publisher,
                "year": year,
                "url": url,
                "domain": domain,
                "content": content_text,
                "description": description,
                "access_date": datetime.now().strftime("%b. %d, %Y")
            }

            print(f"Successfully extracted metadata from {domain}")
            return metadata
        except Exception as e:
            print(f"Error extracting metadata from {url}: {e}")
            return None

    def rank_and_filter_sources(self, all_sources: List[Dict], paragraph: str, min_relevance: float = 0.3) -> List[Dict]:
        if not all_sources:
            return []

        print(f"Ranking and filtering {len(all_sources)} sources...")
        para_emb = self.model.encode(paragraph, convert_to_tensor=True)

        scored_sources = []
        for source in all_sources:
            relevance = self._calculate_enhanced_relevance(source, paragraph, para_emb)
            if relevance >= min_relevance:
                source['final_relevance_score'] = relevance
                scored_sources.append(source)

        scored_sources.sort(key=lambda x: x['final_relevance_score'], reverse=True)
        print(f"✅ {len(scored_sources)} sources passed relevance threshold ({min_relevance})")
        return scored_sources

    def deduplicate_sources(self, sources: List[Dict], similarity_threshold: float = 0.85) -> List[Dict]:
        if len(sources) <= 1:
            return sources

        print(f" Deduplicating {len(sources)} sources...")
        unique_sources = []
        seen_hashes = set()

        for source in sources:
            source_hash = source.get('source_hash')
            if source_hash in seen_hashes:
                continue

            is_duplicate = False
            source_text = f"{source.get('title', '')} {source.get('authors', '')}"

            for existing in unique_sources:
                existing_text = f"{existing.get('title', '')} {existing.get('authors', '')}"
                similarity = SequenceMatcher(None, source_text.lower(), existing_text.lower()).ratio()

                if similarity >= similarity_threshold:
                    if source.get('final_relevance_score', 0) > existing.get('final_relevance_score', 0):
                        unique_sources.remove(existing)
                        break
                    else:
                        is_duplicate = True
                        break

            if not is_duplicate:
                unique_sources.append(source)
                seen_hashes.add(source_hash)

        print(f"Removed {len(sources) - len(unique_sources)} duplicates")
        return unique_sources

    async def insert_citations(self, paragraph: str, query: str = None, relevance_threshold: float = 0.7) -> Tuple[str, List[str]]:
        print("=" * 80)
        print(" CITATION SYSTEM - PROCESSING PARAGRAPH")
        print("=" * 80)

        paragraph = self.preprocess_text(paragraph)

        if not query:
            queries = self.generate_search_queries(paragraph)
            query = queries[0] if queries else paragraph[:100]
            print(f"\n Auto-generated primary query: '{query}'")
        else:
            queries = [query]

        print(f"Input paragraph: '{paragraph[:100]}...'")
        print(f"Relevance: {relevance_threshold}")

        # PHASE 1: Academic Source Search (Concurrently across all APIs for target queries)
        print("\n" + "="*50)
        print("PHASE 1: CONCURRENT ACADEMIC SOURCE SEARCH")
        print("="*50)

        all_academic_sources = []
        async with httpx.AsyncClient(headers={"User-Agent": "Mozilla/5.0 AcademicCiter/1.0"}, follow_redirects=True) as client:
            tasks = []
            for search_query in queries[:2]:
                tasks.append(self.search_semantic_scholar(client, search_query, top_k=8))
                tasks.append(self.search_crossref(client, search_query, top_k=8))
                tasks.append(self.search_arxiv(client, search_query, top_k=8))

            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, list):
                    all_academic_sources.extend(res)
                elif isinstance(res, Exception):
                    print(f"Concurrent academic search error: {res}")

            print(f"\nTotal academic sources found: {len(all_academic_sources)}")

            # PHASE 2: Ranking, Filtering, and Deduplication
            print("\n" + "="*50)
            print("\n PHASE 2: RANKING & FILTERING")
            print("="*50)

            suitable_sources = self.rank_and_filter_sources(all_academic_sources, paragraph, relevance_threshold)
            suitable_sources = self.deduplicate_sources(suitable_sources)

            print(f"Final academic sources: {len(suitable_sources)}")

            # PHASE 3: Web Search Fallback (if no suitable academic sources match)
            if not suitable_sources:
                print("\n" + "="*50)
                print("PHASE 3: WEB SEARCH FALLBACK")
                print("="*50)
                web_sources = await self.search_web_fallback(client, queries[0], paragraph)
                suitable_sources = self.rank_and_filter_sources(web_sources, paragraph, relevance_threshold * 0.8)

        if not suitable_sources:
            print("No suitable sources found for citation")
            return paragraph, []

        print("\n" + "="*50)
        print("PHASE 4: CITATION INSERTION")
        print("="*50)

        return self._insert_citations_with_logic(paragraph, suitable_sources, relevance_threshold)

    def _insert_citations_with_logic(self, paragraph: str, sources: List[Dict], threshold: float) -> Tuple[str, List[str]]:
        sentences = sent_tokenize(paragraph)
        ref_list = []
        ref_counter = 1
        source_to_ref = {}

        best_source = sources[0]
        if best_source['final_relevance_score'] >= 0.70:
            print(f"\nWhole paragraph citation (relevance: {best_source['final_relevance_score']:.3f})")
            citation_key = self._get_source_key(best_source)
            source_to_ref[citation_key] = ref_counter
            ref_list.append(self._format_ieee_citation(ref_counter, best_source))
            cited_paragraph = self._add_citation_to_text(paragraph, ref_counter)
            return cited_paragraph, ref_list

        print("Applying sentence-level citation logic...")
        sentence_citations = []
        sentence_embeddings = self.model.encode(sentences, convert_to_tensor=True)

        for idx, sentence in enumerate(sentences):
            best_match = self._find_best_source_for_sentence(
                sentence, sentence_embeddings[idx], sources, threshold
            )
            if best_match:
                citation_key = self._get_source_key(best_match)
                if citation_key not in source_to_ref:
                    source_to_ref[citation_key] = ref_counter
                    ref_list.append(self._format_ieee_citation(ref_counter, best_match))
                    ref_counter += 1
                sentence_citations.append((idx, source_to_ref[citation_key], best_match['final_relevance_score']))
                print(f"Sentence {idx+1} → [{source_to_ref[citation_key]}] (score: {best_match['final_relevance_score']:.3f})")
            else:
                sentence_citations.append((idx, None, 0))

        optimized_citations = self._optimize_consecutive_citations(sentence_citations)

        cited_sentences = []
        for idx, sentence in enumerate(sentences):
            ref_id = optimized_citations.get(idx)
            if ref_id:
                sentence = self._add_citation_to_text(sentence, ref_id)
            cited_sentences.append(sentence)

        final_paragraph = " ".join(cited_sentences)
        print("=" * 80)
        print(f"SUCCESS: Added {len(ref_list)} unique citations")
        print("=" * 80)

        return final_paragraph, ref_list

    def _calculate_relevance(self, query: str, text: str) -> float:
        if not query or not text:
            return 0.0
        try:
            query_emb = self.model.encode(query, convert_to_tensor=True)
            text_emb = self.model.encode(text, convert_to_tensor=True)
            return util.cos_sim(query_emb, text_emb).item()
        except:
            return 0.0

    def _calculate_enhanced_relevance(self, source: Dict, paragraph: str, para_emb) -> float:
        # Check cache or compute source embedding
        if 'embedding' not in source:
            source_text = f"{source.get('title', '')} {source.get('abstract', '')} {source.get('content', '')}"
            try:
                source['embedding'] = self.model.encode(source_text, convert_to_tensor=True)
            except:
                source['embedding'] = None

        if source['embedding'] is None:
            semantic_score = 0.0
        else:
            try:
                semantic_score = util.cos_sim(para_emb, source['embedding']).item()
            except:
                semantic_score = 0.0

        academic_bonus = 0.1 if source['type'] == 'academic' else 0.0

        citation_bonus = 0.0
        if source['type'] == 'academic':
            citation_count = source.get('citation_count', 0)
            if citation_count > 100:
                citation_bonus = 0.05
            elif citation_count > 50:
                citation_bonus = 0.03
            elif citation_count > 10:
                citation_bonus = 0.01

        recency_bonus = 0.0
        try:
            year = int(source.get('year', '2000'))
            current_year = datetime.now().year
            if year >= current_year - 2:
                recency_bonus = 0.05
            elif year >= current_year - 5:
                recency_bonus = 0.03
        except:
            pass

        total_score = semantic_score + academic_bonus + citation_bonus + recency_bonus
        return min(total_score, 1.0)

    def _generate_hash(self, text: str) -> str:
        return hashlib.md5(text.lower().encode()).hexdigest()[:10]

    def _get_source_key(self, source: Dict) -> str:
        return f"{source.get('title', '')[:50]}_{source.get('authors', '')[:30]}_{source.get('year', '')}"

    def _find_best_source_for_sentence(self, sentence: str, sentence_emb, sources: List[Dict], threshold: float) -> Optional[Dict]:
        best_match = None
        best_score = 0

        for source in sources:
            if 'embedding' not in source or source['embedding'] is None:
                source_text = f"{source.get('title', '')} {source.get('abstract', '')} {source.get('content', '')}"
                try:
                    source['embedding'] = self.model.encode(source_text, convert_to_tensor=True)
                except:
                    continue

            try:
                score = util.cos_sim(sentence_emb, source['embedding']).item()
                if score > best_score and score >= threshold:
                    best_score = score
                    # Copy dict to avoid mutating reference stats for other evaluations
                    best_match = dict(source)
                    best_match['final_relevance_score'] = score
            except:
                continue

        return best_match

    def _optimize_consecutive_citations(self, sentence_citations: List[Tuple]) -> Dict[int, int]:
        optimized = {}
        i = 0
        while i < len(sentence_citations):
            idx, ref_id, score = sentence_citations[i]
            if ref_id is None:
                i += 1
                continue

            consecutive_end = i
            while (consecutive_end + 1 < len(sentence_citations) and
                   sentence_citations[consecutive_end + 1][1] == ref_id):
                consecutive_end += 1

            if consecutive_end > i:
                print(f" \nConsecutive citations found: sentences {i+1}-{consecutive_end+1} → keeping only sentence {consecutive_end+1}")
                optimized[sentence_citations[consecutive_end][0]] = ref_id
            else:
                optimized[idx] = ref_id

            i = consecutive_end + 1
        return optimized

    def _add_citation_to_text(self, text: str, ref_id: int) -> str:
        text = text.strip()
        if text.endswith('.'):
            return text[:-1] + f" [{ref_id}]."
        elif text.endswith(('!', '?')):
            return text[:-1] + f" [{ref_id}]" + text[-1]
        else:
            return text + f" [{ref_id}]"

    def _format_ieee_citation(self, ref_id: int, source: Dict) -> str:
        if source["type"] == "academic":
            authors = source.get('authors', 'Unknown Authors')
            title = source.get('title', 'Unknown Title')
            venue = source.get('venue', 'Unknown Venue')
            year = source.get('year', 'n.d.')
            url = source.get('url', '')
            doi = source.get('doi', '')

            citation = f'[{ref_id}] {authors}, "{title}," {venue}'
            if year != 'n.d.':
                citation += f', {year}'
            if doi:
                citation += f', doi: {doi}'
            elif url:
                citation += f'. [Online]. Available: {url}'
            citation += '.'
            return citation

        elif source["type"] == "web":
            title = source.get('title', 'Unknown Title')
            publisher = source.get('publisher', source.get('domain', 'Unknown Publisher'))
            year = source.get('year', str(datetime.now().year))
            url = source.get('url', '')
            access_date = source.get('access_date', datetime.now().strftime("%b. %d, %Y"))
            return f'[{ref_id}] {publisher}, "{title}," {year}. [Online]. Available: {url}. [Accessed: {access_date}]'
        else:
            return f'[{ref_id}] Unknown source format.'

    # Web selectors
    def _extract_web_title(self, soup) -> str:
        title_sources = [
            soup.find("meta", property="og:title"),
            soup.find("meta", {"name": "twitter:title"}),
            soup.find("h1"),
            soup.title
        ]
        for source in title_sources:
            if source:
                if hasattr(source, 'get') and source.get("content"):
                    return source["content"].strip()
                elif hasattr(source, 'text') and source.text:
                    return source.text.strip()
                elif hasattr(source, 'string') and source.string:
                    return source.string.strip()
        return "Unknown Title"

    def _extract_web_publisher(self, soup, domain: str) -> str:
        org_selectors = [
            ("meta", {"name": "author"}),
            ("meta", {"property": "og:site_name"}),
            ("meta", {"name": "site_name"}),
            ("meta", {"name": "publisher"})
        ]
        for tag, attrs in org_selectors:
            element = soup.find(tag, attrs)
            if element and element.get("content"):
                return element["content"].strip()
        return domain.replace(".com", "").replace(".org", "").replace(".edu", "").title()

    def _extract_web_date(self, soup) -> Tuple[str, str]:
        date_selectors = [
            ("meta", {"name": "publication_date"}),
            ("meta", {"name": "article:published_time"}),
            ("meta", {"property": "article:published_time"}),
            ("meta", {"name": "date"}),
            ("time", {"datetime": True}),
            ("span", {"class": "date"}),
            ("div", {"class": "date"})
        ]
        pub_date = None
        for tag, attrs in date_selectors:
            element = soup.find(tag, attrs)
            if element:
                if element.get("content"):
                    pub_date = element["content"]
                elif element.get("datetime"):
                    pub_date = element["datetime"]
                elif element.text:
                    pub_date = element.text.strip()
                break

        year = str(datetime.now().year)
        if pub_date:
            year_match = re.search(r'(\d{4})', pub_date)
            if year_match:
                year = year_match.group(1)
        return pub_date, year

    def _extract_web_content(self, soup) -> str:
        content_text = ""
        content_selectors = [
            'article', 'main', '[role="main"]', '.content', '.article-content', '.post-content', '.entry-content'
        ]
        for selector in content_selectors:
            elements = soup.select(selector)
            if elements:
                content_text = " ".join([elem.get_text() for elem in elements])
                break
        if not content_text:
            paragraphs = soup.find_all('p')[:15]
            content_text = " ".join([p.get_text() for p in paragraphs if p.get_text().strip()])
        content_text = re.sub(r'\s+', ' ', content_text).strip()
        return content_text[:2000]

    def _extract_web_description(self, soup) -> str:
        desc_selectors = [
            ("meta", {"name": "description"}),
            ("meta", {"property": "og:description"}),
            ("meta", {"name": "twitter:description"})
        ]
        for tag, attrs in desc_selectors:
            element = soup.find(tag, attrs)
            if element and element.get("content"):
                return element["content"].strip()
        return ""

    def _extract_year_from_crossref(self, item: Dict) -> str:
        if item.get("issued") and item["issued"].get("date-parts"):
            date_parts = item["issued"]["date-parts"][0]
            if date_parts and date_parts[0]:
                return str(date_parts[0])
        return "n.d."

    def _extract_title_from_crossref(self, item: Dict) -> str:
        if item.get("title") and isinstance(item["title"], list):
            return item["title"][0]
        return "Unknown Title"

    def _extract_venue_from_crossref(self, item: Dict) -> str:
        if item.get("container-title") and isinstance(item["container-title"], list):
            return item["container-title"][0]
        return "Unknown Venue"


# FastAPI Application Setup
citation_system: Optional[EnhancedCitationSystem] = None

@asynccontextmanager
async def lifespan(app_inst: FastAPI):
    global citation_system
    # Load SentenceTransformers during app startup
    citation_system = EnhancedCitationSystem()
    yield
    # Cleanup if needed
    citation_system = None

app = FastAPI(
    title="Reference Citer API",
    description="Asynchronous API for fetching and injecting IEEE academic citations.",
    version="1.0.0",
    lifespan=lifespan
)

# API Schemas
class CitationRequest(BaseModel):
    paragraph: str
    query: Optional[str] = None
    relevance_threshold: float = 0.60

class CitationResponse(BaseModel):
    cited_text: str
    references: List[str]

@app.post("/api/cite", response_model=CitationResponse)
async def api_cite(req: CitationRequest):
    if not req.paragraph.strip():
        raise HTTPException(status_code=400, detail="Input paragraph content cannot be empty.")
    if citation_system is None:
        raise HTTPException(status_code=503, detail="Citation model is currently loading. Please try again shortly.")
    try:
        cited_text, references = await citation_system.insert_citations(
            paragraph=req.paragraph,
            query=req.query,
            relevance_threshold=req.relevance_threshold
        )
        return CitationResponse(cited_text=cited_text, references=references)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process citation pipeline: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    try:
        # Load premium frontend HTML from the root workspace directory
        with open("index.html", "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        # Fallback if file isn't in Cwd
        try:
            with open(os.path.join(os.path.dirname(__file__), "index.html"), "r", encoding="utf-8") as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        except Exception as e:
            return HTMLResponse(
                content=f"<h1>Error loading index.html</h1><p>Ensure index.html is placed in the active workspace. Error: {str(e)}</p>",
                status_code=500
            )
    except Exception as e:
        return HTMLResponse(content=f"<h1>Internal Server Error</h1><p>{str(e)}</p>", status_code=500)


if __name__ == "__main__":
    import uvicorn
    # Automatically download dependencies on main entrypoint run
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

    print("Starting FastAPI app server on http://127.0.0.1:8000 ...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)