from flask import Flask, request, render_template
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# POS Tag Descriptions
POS_TAGS = {
    "NN": "Noun, singular or mass",
    "NNS": "Noun, plural",
    "NNP": "Proper noun, singular",
    "NNPS": "Proper noun, plural",
    "PRP": "Personal pronoun",
    "PRP$": "Possessive pronoun",
    "VB": "Verb, base form",
    "VBD": "Verb, past tense",
    "VBG": "Verb, gerund or present participle",
    "VBN": "Verb, past participle",
    "VBP": "Verb, non-3rd person singular present",
    "VBZ": "Verb, 3rd person singular present",
    "JJ": "Adjective",
    "JJR": "Adjective, comparative",
    "JJS": "Adjective, superlative",
    "RB": "Adverb",
    "RBR": "Adverb, comparative",
    "RBS": "Adverb, superlative",
    "DT": "Determiner",
    "IN": "Preposition or subordinating conjunction",
    "CC": "Coordinating conjunction",
    "CD": "Cardinal number",
    "EX": "Existential there",
    "FW": "Foreign word",
    "LS": "List item marker",
    "MD": "Modal",
    "PDT": "Predeterminer",
    "POS": "Possessive ending",
    "RP": "Particle",
    "SYM": "Symbol",
    "TO": "to",
    "UH": "Interjection",
    "WDT": "Wh-determiner",
    "WP": "Wh-pronoun",
    "WP$": "Possessive wh-pronoun",
    "WRB": "Wh-adverb",
}

# Define Copular (Be) Verbs
COPULAR_VERBS = {'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}

# Load model and encoders
model = load_model('pos_tagging_model.h5')  

with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    pos_label_encoder = pickle.load(f)

max_len = 104 

def extract_svo_others(words, pos_tags):
    subject = None
    verb = None
    obj = None
    complement = None
    others = []

    for i, (word, tag) in enumerate(zip(words, pos_tags)):
        if (tag.startswith('PRP') or (tag.startswith('NN') and i == 0)) and subject is None:
            subject = word
            continue

        if tag.startswith('VB') and verb is None:
            verb = word
            continue 

        if verb and tag.startswith('NN') and obj is None:
            obj = word
            continue  

        if verb and tag in ['JJ', 'JJR', 'JJS', 'NN', 'NNS', 'NNP', 'NNPS', 'PRP']:
            complement = word
            continue

        others.append(word)

    return subject, verb, obj, complement, ' '.join(others)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        sentence = request.form['sentence']
        words = sentence.split()

        sequences = tokenizer.texts_to_sequences([words])
        padded = pad_sequences(sequences, maxlen=max_len, padding='post')

        predictions = model.predict(padded)
        predicted_tags = np.argmax(predictions, axis=-1)[0]

        decoded_tags = pos_label_encoder.inverse_transform(predicted_tags)

        valid_indices = [i for i, tag in enumerate(decoded_tags) if tag != 'PAD' and i < len(words)]

        words_filtered = [words[i] for i in valid_indices]
        tags_filtered = [decoded_tags[i] for i in valid_indices]

        subject, verb, obj, complement, others = extract_svo_others(words_filtered, tags_filtered)

        if subject and verb:
            if verb.lower() in COPULAR_VERBS:
                if complement or obj:
                    completeness = "Complete sentence."
                else:
                    completeness = "Incomplete sentence. A complement or object is needed after the verb."
            else:
                completeness = "Complete sentence."
        else:
            completeness = "Incomplete sentence. Ensure there is a subject and a predicate."

        return render_template(
            'index.html',
            sentence=sentence,
            words=words_filtered,
            tags=tags_filtered,
            subject=subject,
            verb=verb,
            obj=obj,
            complement=complement,
            others=others,
            completeness=completeness,
            pos_descriptions=POS_TAGS 
        )

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
