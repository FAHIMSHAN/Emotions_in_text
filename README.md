# Emotions_in_text[Uploading 1738_Fahimshan_project_emotions_in_text (1).ipynb…]()
{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "2604e8da",
   "metadata": {},
   "source": [
    "# <span style = \"color:green\"> Text-Based Emotion Detection</span>"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "83b510a2",
   "metadata": {},
   "source": [
    "***"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "122f4ced",
   "metadata": {},
   "source": [
    "Emotion detection (ED) is a brach of sentiment analysis that deals with the extraction and analysis of emotions. The evolution of web 2.0 has put text mining and analysis at the frontiers of organizational success. It helps service provider provide tailor-made services to their customers. Numerous studies are being carried out in the area of text mining and analysis due to the ease in sourcing for data and the vast benefits its deliverable offers."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c909fe91",
   "metadata": {},
   "source": [
    "### Content"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d524212d",
   "metadata": {},
   "source": [
    "There are two columns\n",
    "* Text\n",
    "* Emotion\n",
    "\n",
    "The emotions column has various categories ranging from happiness to sadness to love and fear."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "aa49470e",
   "metadata": {},
   "source": [
    "## Let's Begin"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "4c7f4fa6",
   "metadata": {},
   "source": [
    "### Import necessary libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "e2dd3101",
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import nltk\n",
    "import seaborn as sns"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "70982212",
   "metadata": {},
   "source": [
    "### Read 'Emotion_final.csv' and store it in a dataframe variable"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "4c6c13a5",
   "metadata": {},
   "outputs": [],
   "source": [
    "df=pd.read_csv(\"Emotion_final.csv\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "8997067e",
   "metadata": {},
   "source": [
    "### View head"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "6b346f86",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Text</th>\n",
       "      <th>Emotion</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>i didnt feel humiliated</td>\n",
       "      <td>sadness</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>i can go from feeling so hopeless to so damned...</td>\n",
       "      <td>sadness</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>im grabbing a minute to post i feel greedy wrong</td>\n",
       "      <td>anger</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>i am ever feeling nostalgic about the fireplac...</td>\n",
       "      <td>love</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>i am feeling grouchy</td>\n",
       "      <td>anger</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                                                Text  Emotion\n",
       "0                            i didnt feel humiliated  sadness\n",
       "1  i can go from feeling so hopeless to so damned...  sadness\n",
       "2   im grabbing a minute to post i feel greedy wrong    anger\n",
       "3  i am ever feeling nostalgic about the fireplac...     love\n",
       "4                               i am feeling grouchy    anger"
      ]
     },
     "execution_count": 8,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "f334db80",
   "metadata": {},
   "source": [
    "### Print some of the texts"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 18,
   "id": "f244571e",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "i didnt feel humiliated\n",
      "i can go from feeling so hopeless to so damned hopeful just from being around someone who cares and is awake\n",
      "im grabbing a minute to post i feel greedy wrong\n",
      "i am ever feeling nostalgic about the fireplace i will know that it is still on the property\n",
      "i am feeling grouchy\n",
      "ive been feeling a little burdened lately wasnt sure why that was\n",
      "ive been taking or milligrams or times recommended amount and ive fallen asleep a lot faster but i also feel like so funny\n",
      "i feel as confused about life as a teenager or as jaded as a year old man\n",
      "i have been with petronas for years i feel that petronas has performed well and made a huge profit\n",
      "i feel romantic too\n"
     ]
    }
   ],
   "source": [
    "for i in range (10):\n",
    "    print(df[\"Text\"][i])"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d2faeb5a",
   "metadata": {},
   "source": [
    "### Check unique values in Emotion"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 20,
   "id": "978b6c40",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "array(['sadness', 'anger', 'love', 'surprise', 'fear', 'happy'],\n",
       "      dtype=object)"
      ]
     },
     "execution_count": 20,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df['Emotion'].unique()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "84198187",
   "metadata": {},
   "source": [
    "### View info of the dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 22,
   "id": "0fcc7141",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "<class 'pandas.core.frame.DataFrame'>\n",
      "RangeIndex: 21459 entries, 0 to 21458\n",
      "Data columns (total 2 columns):\n",
      " #   Column   Non-Null Count  Dtype \n",
      "---  ------   --------------  ----- \n",
      " 0   Text     21459 non-null  object\n",
      " 1   Emotion  21459 non-null  object\n",
      "dtypes: object(2)\n",
      "memory usage: 335.4+ KB\n"
     ]
    }
   ],
   "source": [
    "df.info()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "5cee5931",
   "metadata": {},
   "source": [
    "### Check for null values, Remove if any"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 25,
   "id": "cc6776de",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "Text       0\n",
       "Emotion    0\n",
       "dtype: int64"
      ]
     },
     "execution_count": 25,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.isnull().sum()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "873f9caa",
   "metadata": {},
   "source": [
    "### Check for duplicates, Remove if any"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 27,
   "id": "970c774c",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "3"
      ]
     },
     "execution_count": 27,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.duplicated().sum()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 31,
   "id": "fae034d2",
   "metadata": {},
   "outputs": [],
   "source": [
    "df.drop_duplicates(keep='first',inplace=True)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 35,
   "id": "69cf3ad7",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "0"
      ]
     },
     "execution_count": 35,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.duplicated().sum()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "fb162d30",
   "metadata": {},
   "source": [
    "### Print some of the happy text"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 39,
   "id": "1faa2f07-b3fc-45a4-adea-558fc4be2ef0",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "i have been with petronas for years i feel that petronas has performed well and made a huge profit /n\n",
      "i do feel that running is a divine experience and that i can expect to have some type of spiritual encounter /n\n",
      "i have immense sympathy with the general point but as a possible proto writer trying to find time to write in the corners of life and with no sign of an agent let alone a publishing contract this feels a little precious /n\n",
      "i do not feel reassured anxiety is on each side /n\n",
      "i have the feeling she was amused and delighted /n\n",
      "i was able to help chai lifeline with your support and encouragement is a great feeling and i am so glad you were able to help me /n\n",
      "i feel more superior dead chicken or grieving child /n\n",
      "i get giddy over feeling elegant in a perfectly fitted pencil skirt /n\n",
      "i can t imagine a real life scenario where i would be emotionally connected enough with someone to feel totally accepted and safe where it it morally acceptable for me to have close and prolonged physical contact and where sex won t be expected subsequently /n\n",
      "i am not sure what would make me feel content if anything /n\n"
     ]
    }
   ],
   "source": [
    "happy=df[df['Emotion']=='happy']['Text']\n",
    "for Text in happy[:10]:\n",
    "    print(Text,'/n')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 47,
   "id": "e3fe1091",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "i didnt feel humiliated /n\n",
      "i can go from feeling so hopeless to so damned hopeful just from being around someone who cares and is awake /n\n",
      "ive been feeling a little burdened lately wasnt sure why that was /n\n",
      "i feel like i have to make the suffering i m seeing mean something /n\n",
      "i feel low energy i m just thirsty /n\n",
      "i didnt really feel that embarrassed /n\n",
      "i feel pretty pathetic most of the time /n\n",
      "i started feeling sentimental about dolls i had as a child and so began a collection of vintage barbie dolls from the sixties /n\n",
      "i still love my so and wish the best for him i can no longer tolerate the effect that bm has on our lives and the fact that is has turned my so into a bitter angry person who is not always particularly kind to the people around him when he is feeling stressed /n\n",
      "i feel so inhibited in someone elses kitchen like im painting on someone elses picture /n\n"
     ]
    }
   ],
   "source": [
    "sad=df[df['Emotion']=='sadness']['Text']\n",
    "for Text in sad[:10]:\n",
    "    print(Text,'/n')"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "840f8461",
   "metadata": {},
   "source": [
    "### Print some of the surpise texts"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 53,
   "id": "184fab4d",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "ive been taking or milligrams or times recommended amount and ive fallen asleep a lot faster but i also feel like so funny \n",
      "\n",
      "i have seen heard and read over the past couple of days i am left feeling impressed by more than a few companies \n",
      "\n",
      "i keep feeling pleasantly surprised at his supportiveness and also his ease in new situations \n",
      "\n",
      "i am now nearly finished the week detox and i feel amazing \n",
      "\n",
      "i too feel as if i am a stranger in a strange land and i am raising my son in a place that is not his father s ancestral home \n",
      "\n",
      "i started feeling funny and then friday i woke up sick as a dog \n",
      "\n",
      "im certainly not going to sit and tell you whats going on in my personal life but i feel that if you were ever curious about whats going in my life all youd have to do is watch the show \n",
      "\n",
      "im sorry that there wasnt more humor in this post but im not feeling all that funny \n",
      "\n",
      "i want to hold this feeling of shocked awe and wonder forever \n",
      "\n",
      "i will enclose her verses on her could not weigh much more thinking and feeling curious to hear the odd couple \n",
      "\n"
     ]
    }
   ],
   "source": [
    "surprise=df[df[\"Emotion\"]=='surprise']['Text']\n",
    "\n",
    "for text in surprise[:10]:\n",
    "    print(text,'\\n')"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "293ddc77",
   "metadata": {},
   "source": [
    "### Plot a countplot of Emotions"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 55,
   "id": "c6c5c59c",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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2Dk6Hh4eWrx4sRISEhQZGalhw4ZpypQpudpH48aNNXPmTE2bNk1RUVFavXq1hg0b5nRJqk2bNvr6668VFxen++67Tw0aNNC0adNUvnx5V7cEAABczFR3XblC3759dfDgQW3atClfj3N9xjh3XaEw4a4rAK6Qm7uuCuylK1f517/+pVatWsnf31/ffvut5s+frw8//NDdZQEAABco9EFn+/btmjx5si5cuKCIiAjNmDFDzz77rLvLAgAALlDog86SJUvcXQIAAMgnBXYyMgAAwK0QdAAAgGkRdAAAgGkRdAAAgGkRdAAAgGkRdAAAgGkV+tvL3W3jm91v+VRHAACQN5zRAQAApkXQAQAApkXQAQAApkXQAQAApkXQAQAApkXQAQAApkXQAQAApsVzdNws5pXPVcTb191lIBsJU2LdXQIA4DZxRgcAAJgWQQcAAJgWQQcAAJgWQQcAAJgWQQcAAJgWQQcAAJgWQQcAAJgWQQcAAJhWnh8YaLfbdfjwYaWmpsputzuti4mJue3CAAAAbleegs62bdv05JNP6sSJEzIMw2mdxWJRZmamS4pzpaZNm6pOnTqaPn26u0sBAAB3SJ6CTv/+/RUdHa1Vq1YpJCREFovF1XUBAADctjwFnUOHDunLL79UpUqVXF0PAACAy+RpMvIDDzygw4cPu7qWO+bcuXOKjY1ViRIl5Ofnp7Zt2+rQoUOSpLS0NPn6+mr16tVO2yxbtkz+/v66ePGiJOmXX35R165dVaJECZUsWVKdOnXS8ePH73QrAADgJvIUdAYNGqThw4dr3rx5SkhI0N69e51ed7vevXtr586dWrlypbZu3SrDMNSuXTtdvXpVVqtV7du318KFC522WbRokTp16qRixYrp8uXLatasmYoVK6aNGzdq8+bNKlasmB5++GFlZGRke8z09HTZbDanFwAAyF95unT1j3/8Q5LUp08fxzKLxSLDMO7aycjXHTp0SCtXrtSPP/6oRo0aSZIWLlyosLAwrVixQo8//rh69Oih2NhYXb58WX5+frLZbFq1apWWLl0qSVq8eLE8PDw0Z84cx/ykuXPnqnjx4lq/fr1at26d5bgTJ07U+PHj71yjAAAgb0Hn2LFjrq7jjklOTpanp6ceeOABx7KSJUuqatWqSk5OliS1b99enp6eWrlypbp166alS5cqICDAEWASEhJ0+PBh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",
      "text/plain": [
       "<Figure size 600x300 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "plt.figure(figsize=(6,3))\n",
    "sns.countplot(data=df,y='Emotion')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "19158d44",
   "metadata": {},
   "source": [
    "### Convert Emotions column to numerical values using Label encoder"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 59,
   "id": "e6d6dd98",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.preprocessing import LabelEncoder"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 61,
   "id": "55ce396a",
   "metadata": {},
   "outputs": [],
   "source": [
    "le = LabelEncoder()\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 63,
   "id": "1b75a939",
   "metadata": {},
   "outputs": [],
   "source": [
    "df['Emotion']= le.fit_transform(df['Emotion'])"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 65,
   "id": "d83147c1",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Text</th>\n",
       "      <th>Emotion</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>i didnt feel humiliated</td>\n",
       "      <td>4</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>i can go from feeling so hopeless to so damned...</td>\n",
       "      <td>4</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>im grabbing a minute to post i feel greedy wrong</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>i am ever feeling nostalgic about the fireplac...</td>\n",
       "      <td>3</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>i am feeling grouchy</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                                                Text  Emotion\n",
       "0                            i didnt feel humiliated        4\n",
       "1  i can go from feeling so hopeless to so damned...        4\n",
       "2   im grabbing a minute to post i feel greedy wrong        0\n",
       "3  i am ever feeling nostalgic about the fireplac...        3\n",
       "4                               i am feeling grouchy        0"
      ]
     },
     "execution_count": 65,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d66e0e98",
   "metadata": {},
   "source": [
    "### Store the classes in a list\n",
    "* use le.classes_ to fetch the classes"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 67,
   "id": "2ffd293d",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "['anger', 'fear', 'happy', 'love', 'sadness', 'surprise']"
      ]
     },
     "execution_count": 67,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "classes=list(le.classes_)\n",
    "classes"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "5c709449",
   "metadata": {},
   "source": [
    "### Import WordNetLemmatizer, stopwords"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 73,
   "id": "f61cac78",
   "metadata": {},
   "outputs": [],
   "source": [
    "from nltk.stem import WordNetLemmatizer"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "9c9ca038",
   "metadata": {},
   "source": [
    "### Create a function to preprocess the text (lemmatize,lower,remove stopwords, remove special characters)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 83,
   "id": "efa8aaf2",
   "metadata": {},
   "outputs": [],
   "source": [
    "from nltk.stem import WordNetLemmatizer\n",
    "from nltk.corpus import stopwords\n",
    "import re"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 88,
   "id": "7deeb384-9edc-453e-965f-433b4008cb53",
   "metadata": {},
   "outputs": [],
   "source": [
    "def preprocess(sentence):\n",
    "    text=re.sub(r'[^0-9a-zA-Z]+',' ',sentence).split()\n",
    "    words=[x.lower() for x in text if x not in stopwords.words('english')]\n",
    "    lemma=WordNetLemmatizer()\n",
    "    word=[lemma.lemmatize(word,'v') for word in words]\n",
    "    word=' '.join(word)\n",
    "    return word"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "a86170ac",
   "metadata": {},
   "source": [
    "### Apply the function to Text in our dataframe"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fdc359a0",
   "metadata": {},
   "outputs": [],
   "source": [
    "df['Text']=df['Text'].apply(preprocess)\n",
    "print(df['Text'])"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "19f7ae3c",
   "metadata": {},
   "source": [
    "### View some of the texts after preprocessing"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "017419a7",
   "metadata": {},
   "outputs": [],
   "source": [
    "for i in range (10):\n",
    "    print(df['text'][i],'/n')\n",
    "    "
   ]
  },
  {
   "cell_type": "markdown",
   "id": "77eda1ba",
   "metadata": {},
   "source": [
    "### Convert text to vectors"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 116,
   "id": "8b686986",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.feature_extraction.text import CountVectorizer"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 118,
   "id": "b7a277ab",
   "metadata": {},
   "outputs": [],
   "source": [
    "cv= CountVectorizer()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 120,
   "id": "f479ff5e",
   "metadata": {},
   "outputs": [],
   "source": [
    "X=cv.fit_transform(df['Text']).toarray()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 122,
   "id": "3a652f4f",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "(21456, 15479)"
      ]
     },
     "execution_count": 122,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "X.shape"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1e1f800b",
   "metadata": {},
   "source": [
    "### Split the dataset into training and Testing set"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 125,
   "id": "5da4974e",
   "metadata": {},
   "outputs": [],
   "source": [
    "y=df['Emotion']"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 128,
   "id": "03a0eebf",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import train_test_split"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 130,
   "id": "e8c19d5d-fd56-4aa5-98b1-2f7bc6c26fb7",
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=100)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "2e790efc",
   "metadata": {},
   "source": [
    "### Create a Random forest classifier model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 132,
   "id": "2601ff2b",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.ensemble import RandomForestClassifier"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 134,
   "id": "53a8f0b0",
   "metadata": {},
   "outputs": [],
   "source": [
    "model=RandomForestClassifier(n_estimators=50)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "9512f737",
   "metadata": {},
   "source": [
    "### Train the model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 138,
   "id": "d090100f",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<style>#sk-container-id-2 {\n",
       "  /* Definition of color scheme common for light and dark mode */\n",
       "  --sklearn-color-text: black;\n",
       "  --sklearn-color-line: gray;\n",
       "  /* Definition of color scheme for unfitted estimators */\n",
       "  --sklearn-color-unfitted-level-0: #fff5e6;\n",
       "  --sklearn-color-unfitted-level-1: #f6e4d2;\n",
       "  --sklearn-color-unfitted-level-2: #ffe0b3;\n",
       "  --sklearn-color-unfitted-level-3: chocolate;\n",
       "  /* Definition of color scheme for fitted estimators */\n",
       "  --sklearn-color-fitted-level-0: #f0f8ff;\n",
       "  --sklearn-color-fitted-level-1: #d4ebff;\n",
       "  --sklearn-color-fitted-level-2: #b3dbfd;\n",
       "  --sklearn-color-fitted-level-3: cornflowerblue;\n",
       "\n",
       "  /* Specific color for light theme */\n",
       "  --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
       "  --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, white)));\n",
       "  --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));\n",
       "  --sklearn-color-icon: #696969;\n",
       "\n",
       "  @media (prefers-color-scheme: dark) {\n",
       "    /* Redefinition of color scheme for dark theme */\n",
       "    --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
       "    --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, #111)));\n",
       "    --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));\n",
       "    --sklearn-color-icon: #878787;\n",
       "  }\n",
       "}\n",
       "\n",
       "#sk-container-id-2 {\n",
       "  color: var(--sklearn-color-text);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 pre {\n",
       "  padding: 0;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 input.sk-hidden--visually {\n",
       "  border: 0;\n",
       "  clip: rect(1px 1px 1px 1px);\n",
       "  clip: rect(1px, 1px, 1px, 1px);\n",
       "  height: 1px;\n",
       "  margin: -1px;\n",
       "  overflow: hidden;\n",
       "  padding: 0;\n",
       "  position: absolute;\n",
       "  width: 1px;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-dashed-wrapped {\n",
       "  border: 1px dashed var(--sklearn-color-line);\n",
       "  margin: 0 0.4em 0.5em 0.4em;\n",
       "  box-sizing: border-box;\n",
       "  padding-bottom: 0.4em;\n",
       "  background-color: var(--sklearn-color-background);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-container {\n",
       "  /* jupyter's `normalize.less` sets `[hidden] { display: none; }`\n",
       "     but bootstrap.min.css set `[hidden] { display: none !important; }`\n",
       "     so we also need the `!important` here to be able to override the\n",
       "     default hidden behavior on the sphinx rendered scikit-learn.org.\n",
       "     See: https://github.com/scikit-learn/scikit-learn/issues/21755 */\n",
       "  display: inline-block !important;\n",
       "  position: relative;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-text-repr-fallback {\n",
       "  display: none;\n",
       "}\n",
       "\n",
       "div.sk-parallel-item,\n",
       "div.sk-serial,\n",
       "div.sk-item {\n",
       "  /* draw centered vertical line to link estimators */\n",
       "  background-image: linear-gradient(var(--sklearn-color-text-on-default-background), var(--sklearn-color-text-on-default-background));\n",
       "  background-size: 2px 100%;\n",
       "  background-repeat: no-repeat;\n",
       "  background-position: center center;\n",
       "}\n",
       "\n",
       "/* Parallel-specific style estimator block */\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel-item::after {\n",
       "  content: \"\";\n",
       "  width: 100%;\n",
       "  border-bottom: 2px solid var(--sklearn-color-text-on-default-background);\n",
       "  flex-grow: 1;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel {\n",
       "  display: flex;\n",
       "  align-items: stretch;\n",
       "  justify-content: center;\n",
       "  background-color: var(--sklearn-color-background);\n",
       "  position: relative;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel-item {\n",
       "  display: flex;\n",
       "  flex-direction: column;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel-item:first-child::after {\n",
       "  align-self: flex-end;\n",
       "  width: 50%;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel-item:last-child::after {\n",
       "  align-self: flex-start;\n",
       "  width: 50%;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-parallel-item:only-child::after {\n",
       "  width: 0;\n",
       "}\n",
       "\n",
       "/* Serial-specific style estimator block */\n",
       "\n",
       "#sk-container-id-2 div.sk-serial {\n",
       "  display: flex;\n",
       "  flex-direction: column;\n",
       "  align-items: center;\n",
       "  background-color: var(--sklearn-color-background);\n",
       "  padding-right: 1em;\n",
       "  padding-left: 1em;\n",
       "}\n",
       "\n",
       "\n",
       "/* Toggleable style: style used for estimator/Pipeline/ColumnTransformer box that is\n",
       "clickable and can be expanded/collapsed.\n",
       "- Pipeline and ColumnTransformer use this feature and define the default style\n",
       "- Estimators will overwrite some part of the style using the `sk-estimator` class\n",
       "*/\n",
       "\n",
       "/* Pipeline and ColumnTransformer style (default) */\n",
       "\n",
       "#sk-container-id-2 div.sk-toggleable {\n",
       "  /* Default theme specific background. It is overwritten whether we have a\n",
       "  specific estimator or a Pipeline/ColumnTransformer */\n",
       "  background-color: var(--sklearn-color-background);\n",
       "}\n",
       "\n",
       "/* Toggleable label */\n",
       "#sk-container-id-2 label.sk-toggleable__label {\n",
       "  cursor: pointer;\n",
       "  display: block;\n",
       "  width: 100%;\n",
       "  margin-bottom: 0;\n",
       "  padding: 0.5em;\n",
       "  box-sizing: border-box;\n",
       "  text-align: center;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 label.sk-toggleable__label-arrow:before {\n",
       "  /* Arrow on the left of the label */\n",
       "  content: \"▸\";\n",
       "  float: left;\n",
       "  margin-right: 0.25em;\n",
       "  color: var(--sklearn-color-icon);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 label.sk-toggleable__label-arrow:hover:before {\n",
       "  color: var(--sklearn-color-text);\n",
       "}\n",
       "\n",
       "/* Toggleable content - dropdown */\n",
       "\n",
       "#sk-container-id-2 div.sk-toggleable__content {\n",
       "  max-height: 0;\n",
       "  max-width: 0;\n",
       "  overflow: hidden;\n",
       "  text-align: left;\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-0);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-toggleable__content.fitted {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-0);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-toggleable__content pre {\n",
       "  margin: 0.2em;\n",
       "  border-radius: 0.25em;\n",
       "  color: var(--sklearn-color-text);\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-0);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-toggleable__content.fitted pre {\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-0);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 input.sk-toggleable__control:checked~div.sk-toggleable__content {\n",
       "  /* Expand drop-down */\n",
       "  max-height: 200px;\n",
       "  max-width: 100%;\n",
       "  overflow: auto;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {\n",
       "  content: \"▾\";\n",
       "}\n",
       "\n",
       "/* Pipeline/ColumnTransformer-specific style */\n",
       "\n",
       "#sk-container-id-2 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
       "  color: var(--sklearn-color-text);\n",
       "  background-color: var(--sklearn-color-unfitted-level-2);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-label.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
       "  background-color: var(--sklearn-color-fitted-level-2);\n",
       "}\n",
       "\n",
       "/* Estimator-specific style */\n",
       "\n",
       "/* Colorize estimator box */\n",
       "#sk-container-id-2 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-2);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-estimator.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-2);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-label label.sk-toggleable__label,\n",
       "#sk-container-id-2 div.sk-label label {\n",
       "  /* The background is the default theme color */\n",
       "  color: var(--sklearn-color-text-on-default-background);\n",
       "}\n",
       "\n",
       "/* On hover, darken the color of the background */\n",
       "#sk-container-id-2 div.sk-label:hover label.sk-toggleable__label {\n",
       "  color: var(--sklearn-color-text);\n",
       "  background-color: var(--sklearn-color-unfitted-level-2);\n",
       "}\n",
       "\n",
       "/* Label box, darken color on hover, fitted */\n",
       "#sk-container-id-2 div.sk-label.fitted:hover label.sk-toggleable__label.fitted {\n",
       "  color: var(--sklearn-color-text);\n",
       "  background-color: var(--sklearn-color-fitted-level-2);\n",
       "}\n",
       "\n",
       "/* Estimator label */\n",
       "\n",
       "#sk-container-id-2 div.sk-label label {\n",
       "  font-family: monospace;\n",
       "  font-weight: bold;\n",
       "  display: inline-block;\n",
       "  line-height: 1.2em;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-label-container {\n",
       "  text-align: center;\n",
       "}\n",
       "\n",
       "/* Estimator-specific */\n",
       "#sk-container-id-2 div.sk-estimator {\n",
       "  font-family: monospace;\n",
       "  border: 1px dotted var(--sklearn-color-border-box);\n",
       "  border-radius: 0.25em;\n",
       "  box-sizing: border-box;\n",
       "  margin-bottom: 0.5em;\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-0);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-estimator.fitted {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-0);\n",
       "}\n",
       "\n",
       "/* on hover */\n",
       "#sk-container-id-2 div.sk-estimator:hover {\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-2);\n",
       "}\n",
       "\n",
       "#sk-container-id-2 div.sk-estimator.fitted:hover {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-2);\n",
       "}\n",
       "\n",
       "/* Specification for estimator info (e.g. \"i\" and \"?\") */\n",
       "\n",
       "/* Common style for \"i\" and \"?\" */\n",
       "\n",
       ".sk-estimator-doc-link,\n",
       "a:link.sk-estimator-doc-link,\n",
       "a:visited.sk-estimator-doc-link {\n",
       "  float: right;\n",
       "  font-size: smaller;\n",
       "  line-height: 1em;\n",
       "  font-family: monospace;\n",
       "  background-color: var(--sklearn-color-background);\n",
       "  border-radius: 1em;\n",
       "  height: 1em;\n",
       "  width: 1em;\n",
       "  text-decoration: none !important;\n",
       "  margin-left: 1ex;\n",
       "  /* unfitted */\n",
       "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
       "  color: var(--sklearn-color-unfitted-level-1);\n",
       "}\n",
       "\n",
       ".sk-estimator-doc-link.fitted,\n",
       "a:link.sk-estimator-doc-link.fitted,\n",
       "a:visited.sk-estimator-doc-link.fitted {\n",
       "  /* fitted */\n",
       "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
       "  color: var(--sklearn-color-fitted-level-1);\n",
       "}\n",
       "\n",
       "/* On hover */\n",
       "div.sk-estimator:hover .sk-estimator-doc-link:hover,\n",
       ".sk-estimator-doc-link:hover,\n",
       "div.sk-label-container:hover .sk-estimator-doc-link:hover,\n",
       ".sk-estimator-doc-link:hover {\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-3);\n",
       "  color: var(--sklearn-color-background);\n",
       "  text-decoration: none;\n",
       "}\n",
       "\n",
       "div.sk-estimator.fitted:hover .sk-estimator-doc-link.fitted:hover,\n",
       ".sk-estimator-doc-link.fitted:hover,\n",
       "div.sk-label-container:hover .sk-estimator-doc-link.fitted:hover,\n",
       ".sk-estimator-doc-link.fitted:hover {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-3);\n",
       "  color: var(--sklearn-color-background);\n",
       "  text-decoration: none;\n",
       "}\n",
       "\n",
       "/* Span, style for the box shown on hovering the info icon */\n",
       ".sk-estimator-doc-link span {\n",
       "  display: none;\n",
       "  z-index: 9999;\n",
       "  position: relative;\n",
       "  font-weight: normal;\n",
       "  right: .2ex;\n",
       "  padding: .5ex;\n",
       "  margin: .5ex;\n",
       "  width: min-content;\n",
       "  min-width: 20ex;\n",
       "  max-width: 50ex;\n",
       "  color: var(--sklearn-color-text);\n",
       "  box-shadow: 2pt 2pt 4pt #999;\n",
       "  /* unfitted */\n",
       "  background: var(--sklearn-color-unfitted-level-0);\n",
       "  border: .5pt solid var(--sklearn-color-unfitted-level-3);\n",
       "}\n",
       "\n",
       ".sk-estimator-doc-link.fitted span {\n",
       "  /* fitted */\n",
       "  background: var(--sklearn-color-fitted-level-0);\n",
       "  border: var(--sklearn-color-fitted-level-3);\n",
       "}\n",
       "\n",
       ".sk-estimator-doc-link:hover span {\n",
       "  display: block;\n",
       "}\n",
       "\n",
       "/* \"?\"-specific style due to the `<a>` HTML tag */\n",
       "\n",
       "#sk-container-id-2 a.estimator_doc_link {\n",
       "  float: right;\n",
       "  font-size: 1rem;\n",
       "  line-height: 1em;\n",
       "  font-family: monospace;\n",
       "  background-color: var(--sklearn-color-background);\n",
       "  border-radius: 1rem;\n",
       "  height: 1rem;\n",
       "  width: 1rem;\n",
       "  text-decoration: none;\n",
       "  /* unfitted */\n",
       "  color: var(--sklearn-color-unfitted-level-1);\n",
       "  border: var(--sklearn-color-unfitted-level-1) 1pt solid;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 a.estimator_doc_link.fitted {\n",
       "  /* fitted */\n",
       "  border: var(--sklearn-color-fitted-level-1) 1pt solid;\n",
       "  color: var(--sklearn-color-fitted-level-1);\n",
       "}\n",
       "\n",
       "/* On hover */\n",
       "#sk-container-id-2 a.estimator_doc_link:hover {\n",
       "  /* unfitted */\n",
       "  background-color: var(--sklearn-color-unfitted-level-3);\n",
       "  color: var(--sklearn-color-background);\n",
       "  text-decoration: none;\n",
       "}\n",
       "\n",
       "#sk-container-id-2 a.estimator_doc_link.fitted:hover {\n",
       "  /* fitted */\n",
       "  background-color: var(--sklearn-color-fitted-level-3);\n",
       "}\n",
       "</style><div id=\"sk-container-id-2\" class=\"sk-top-container\"><div class=\"sk-text-repr-fallback\"><pre>RandomForestClassifier(n_estimators=50)</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class=\"sk-container\" hidden><div class=\"sk-item\"><div class=\"sk-estimator fitted sk-toggleable\"><input class=\"sk-toggleable__control sk-hidden--visually\" id=\"sk-estimator-id-2\" type=\"checkbox\" checked><label for=\"sk-estimator-id-2\" class=\"sk-toggleable__label fitted sk-toggleable__label-arrow fitted\">&nbsp;&nbsp;RandomForestClassifier<a class=\"sk-estimator-doc-link fitted\" rel=\"noreferrer\" target=\"_blank\" href=\"https://scikit-learn.org/1.4/modules/generated/sklearn.ensemble.RandomForestClassifier.html\">?<span>Documentation for RandomForestClassifier</span></a><span class=\"sk-estimator-doc-link fitted\">i<span>Fitted</span></span></label><div class=\"sk-toggleable__content fitted\"><pre>RandomForestClassifier(n_estimators=50)</pre></div> </div></div></div></div>"
      ],
      "text/plain": [
       "RandomForestClassifier(n_estimators=50)"
      ]
     },
     "execution_count": 138,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "model.fit(X_train,y_train)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "bff836e3",
   "metadata": {},
   "source": [
    "### Check the score of the model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 139,
   "id": "74b8eada",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "0.9977362008123044"
      ]
     },
     "execution_count": 139,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "model.score(X_train,y_train)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d15ebf84",
   "metadata": {},
   "source": [
    "### Make predictions with X_test"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 143,
   "id": "d42d09c2",
   "metadata": {},
   "outputs": [],
   "source": [
    "y_pred=model.predict(X_test)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "247d311d",
   "metadata": {},
   "source": [
    "### Check the accuracy of our prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 145,
   "id": "a00adad5",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.metrics import accuracy_score, confusion_matrix, classification_report"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 146,
   "id": "4bf92784",
   "metadata": {},
   "outputs": [],
   "source": [
    "acuracy_score=(y_test,y_pred)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "833e9694",
   "metadata": {},
   "source": [
    "### Create confusion matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 150,
   "id": "aa2a0409",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 600x300 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "plt.figure(figsize=(6,3))\n",
    "sns.heatmap(confusion_matrix(y_test,y_pred),annot=True,fmt='d')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c7b04d19",
   "metadata": {},
   "source": [
    "### Create classification report"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 152,
   "id": "4908bf35",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "              precision    recall  f1-score   support\n",
      "\n",
      "           0       0.79      0.89      0.84       867\n",
      "           1       0.84      0.81      0.83       820\n",
      "           2       0.89      0.89      0.89      2091\n",
      "           3       0.74      0.70      0.72       487\n",
      "           4       0.92      0.89      0.90      1908\n",
      "           5       0.75      0.73      0.74       264\n",
      "\n",
      "    accuracy                           0.86      6437\n",
      "   macro avg       0.82      0.82      0.82      6437\n",
      "weighted avg       0.86      0.86      0.86      6437\n",
      "\n"
     ]
    }
   ],
   "source": [
    "print(classification_report(y_test,y_pred))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "f5545c8b",
   "metadata": {},
   "source": [
    "***"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "148ad057",
   "metadata": {},
   "source": [
    "# <center><a href = \"http://edure.in/\"><span style = \"color:CornflowerBlue; font-family:Courier New;font-size:40px\">EDURE LEARNING</span></a></center>"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.4"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
