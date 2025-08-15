import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import re
from collections import Counter
file_path = r"C:\PRODIGY\TASK-5\US_Accidents_March23.csv\US_Accidents_March23.csv"
df = pd.read_csv(file_path, names=["id", "entity", "label", "text"])
print("Sample Data:\n", df.head())
def clean_text(text):
    text = str(text)  
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)  
    text = re.sub(r'@\w+|#', '', text)  
    text = re.sub(r'[^A-Za-z\s]', '', text)  
    text = text.lower().strip()  
    return text
df['clean_text'] = df['text'].apply(clean_text)
def get_sentiment(text):
    analysis = TextBlob(text)
    if analysis.sentiment.polarity > 0:
        return 'Positive'
    elif analysis.sentiment.polarity == 0:
        return 'Neutral'
    else:
        return 'Negative'
df['sentiment'] = df['clean_text'].apply(get_sentiment)
print("\nSentiment Distribution:\n", df['sentiment'].value_counts())
plt.figure(figsize=(6, 4))
sns.countplot(x='sentiment', hue='sentiment', data=df, palette='viridis', legend=False)
plt.title('Sentiment Distribution')
plt.tight_layout()
plt.show()
positive_words = ' '.join(df[df['sentiment'] == 'Positive']['clean_text']).split()
negative_words = ' '.join(df[df['sentiment'] == 'Negative']['clean_text']).split()
pos_freq = Counter(positive_words).most_common(10)
neg_freq = Counter(negative_words).most_common(10)
pos_df = pd.DataFrame(pos_freq, columns=['word', 'count'])
neg_df = pd.DataFrame(neg_freq, columns=['word', 'count'])
plt.figure(figsize=(6, 4))
sns.barplot(x='count', y='word', hue='word', data=pos_df, palette='Greens', legend=False)
plt.title('Top Positive Words')
plt.tight_layout()
plt.show()
plt.figure(figsize=(6, 4))
sns.barplot(x='count', y='word', hue='word', data=neg_df, palette='Reds', legend=False)
plt.title('Top Negative Words')
plt.tight_layout()
plt.show()