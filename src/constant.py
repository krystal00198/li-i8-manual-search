from pathlib import Path

base_dir = str(Path(__file__).resolve().parent.parent) + "/"

pdf_path = base_dir + "data/Lixiang_i8_Manual.pdf"
stopwords_path = base_dir + "data/stopwords.txt"
image_save_dir = base_dir + "data/saved_images_lixiang_i8"
raw_docs_path = base_dir + "data/processed_docs_lixiang_i8/raw_docs.pkl"
clean_docs_path = base_dir + "data/processed_docs_lixiang_i8/clean_docs.pkl"
split_docs_path = base_dir + "data/processed_docs_lixiang_i8/split_docs.pkl"
bm25_pickle_path = base_dir + "data/saved_index_lixiang_i8/bm25retriever.pkl"
tfidf_pickle_path = base_dir + "data/saved_index_lixiang_i8/tfidfretriever.pkl"
