import pandas as pd
import time
import os
from email.mime.text import MIMEText
import smtplib
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imap_tools import MailBox


@st.cache_data
def load_data():
    base_path = os.path.join(os.path.dirname(__file__), "data")
    
    df1 = pd.read_csv(os.path.join(base_path, "SMSSpamCollection"), sep="\t", header=None,
                      names=["label", "message"])
    
    df2 = pd.read_csv(os.path.join(base_path, "spamhamdata0.csv"), sep=';', header=None,
                      names=['label', 'message'], encoding='utf-8', quotechar='"',
                      on_bad_lines='skip')
    
    df3_raw = pd.read_csv(os.path.join(base_path, "spam.csv"), header=None, encoding='utf-8',
                          on_bad_lines='skip')
    df3 = df3_raw[0].str.split('\t', n=1, expand=True)
    df3 = df3.dropna()
    df3.columns = ['label', 'message']
    df3['message'] = df3['message'].str.replace(r";+$", "", regex=True)
    
    df = pd.concat([df1, df2, df3], ignore_index=True)
    return df.dropna(subset=["message", "label"])


@st.cache_resource
def train_models():
    df = load_data()
    X = df['message']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    vectorizer = TfidfVectorizer()
    X_train_vect = vectorizer.fit_transform(X_train)
    X_test_vect = vectorizer.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(),
        "SVM": svm.SVC(),
        "Logistic Regression": LogisticRegression(max_iter=300),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(100,), solver='adam', alpha=1e-4,
                                        learning_rate='adaptive', max_iter=100, random_state=1)
    }

    for name, model in models.items():
        model.fit(X_train_vect, y_train)

   
    spam_msgs = X_train[y_train == 'spam']
    ham_msgs = X_train[y_train == 'ham']

    all_words = set()
    spam_word_counts = {}
    ham_word_counts = {}

    for msg in spam_msgs:
        words = msg.lower().split()
        all_words.update(words)
        for word in words:
            spam_word_counts[word] = spam_word_counts.get(word, 0) + 1

    for msg in ham_msgs:
        words = msg.lower().split()
        all_words.update(words)
        for word in words:
            ham_word_counts[word] = ham_word_counts.get(word, 0) + 1

    vocab_size = len(all_words)
    total_spam_words = sum(spam_word_counts.values())
    total_ham_words = sum(ham_word_counts.values())

    spam_probs = {word: (count + 1) / (total_spam_words + vocab_size) for word, count in spam_word_counts.items()}
    ham_probs = {word: (count + 1) / (total_ham_words + vocab_size) for word, count in ham_word_counts.items()}

    p_spam = len(spam_msgs) / len(X_train)
    p_ham = len(ham_msgs) / len(X_train)

    nb_info = {
        'spam_probs': spam_probs,
        'ham_probs': ham_probs,
        'p_spam': p_spam,
        'p_ham': p_ham,
        'vocab_size': vocab_size,
        'total_spam_words': total_spam_words,
        'total_ham_words': total_ham_words
    }

    return vectorizer, models, nb_info, X_test, y_test, X_train, y_train


def predict_naive_bayes(text, nb_info):
    words = text.lower().split()
    spam_score = nb_info['p_spam']
    ham_score = nb_info['p_ham']
    for word in words:
        spam_score *= nb_info['spam_probs'].get(word, 1 / (nb_info['total_spam_words'] + nb_info['vocab_size']))
        ham_score *= nb_info['ham_probs'].get(word, 1 / (nb_info['total_ham_words'] + nb_info['vocab_size']))
    return 'spam' if spam_score > ham_score else 'ham'


def run_test(model, model_name, X_test, y_test, vectorizer, nb_info=None):
    correct = 0
    y_true = []
    y_pred = []
    for email, label in zip(X_test, y_test):
        if model_name == "Naive Bayes":
            pred = predict_naive_bayes(email, nb_info)
        else:
            x_vect = vectorizer.transform([email])
            pred = model.predict(x_vect)[0]
        y_true.append(label)
        y_pred.append(pred)
        if pred == label:
            correct += 1
        else:
            st.write("Misclassified:")
            st.write(f"Email: {email}")
            st.write(f"Prediction: {pred} | Actual: {label}\n")
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label='spam')
    rec = recall_score(y_true, y_pred, pos_label='spam')
    f1 = f1_score(y_true, y_pred, pos_label='spam')
    return acc, prec, rec, f1


def datashow(df, spam_count, ham_count, p_spam, p_ham):
    st.title("Data Overview")
    col1, col2 = st.columns(2)
    col1.metric("Spam", spam_count, f"{p_spam:.2%}")
    col2.metric("Ham", ham_count, f"{p_ham:.2%}")
    v = st.slider("Choose number of rows to display:", 0, len(df), 10)
    st.dataframe(df.sample(v))


def model_info(model_name):
    info_dict = {
        "Naive Bayes": {
            "title": "Naive Bayes",
            "desc": ("Naive Bayes is a classification algorithm based on Bayes' theorem, "
            "which assumes that features are independent of each other."
            " It is simple, fast, and often used for spam detection or sentiment analysis."),
            "formula": r"\text{Score}(C) = P(C) \cdot \prod_{i=1}^{n} P(x_i \mid C)"
        },
        "Random Forest": {
            "title": "Random Forest",
            "desc": ("Random Forest is a powerful machine learning algorithm based on a "
                     "set of decision trees. It combines the predictions of several trees to "
                     "improve the accuracy and robustness of the model. Each tree is trained on a "
                     "random sample of the data, and the final decision is made by majority vote "
                     "(classification) or average (regression). Thanks to this approach, Random Forest reduces "
                     "the risk of overfitting and offers excellent performance on complex and varied data.")
        },
        "SVM": {
            "title": "SVM (Support Vector Machine)",
            "desc": ("Le SVM est un algorithme de classification qui cherche à séparer les classes à l'aide "
                     "d'un hyperplan optimal, c'est-à-dire celui qui maximise la marge entre les données des "
                     "deux classes. Il est bien adapté aux données textuelles à haute dimension comme les "
                     "messages vectorisés, et donne souvent de très bonnes performances même avec peu de bruit. "
                     "Il est robuste, mais peut devenir plus lent sur de grands ensembles de données.")
        },
        "Logistic Regression": {
            "title": "Régression Logistique",
            "desc": ("Despite its name, logistic regression is a classification model. It predicts the probability "
            "that a sample belongs to a class (spam or ham) using a sigmoid function. "
            "It is a simple model, quick to train, and performs well if the data are"
            " linearly separable. It is often used as a benchmark in classification projects.")
        },
        "MLPClassifier": {
            "title": "MLPClassifier (Perceptron Multicouche)",
            "desc": ("The multilayer perceptron is a type of artificial neural network composed "
            "of at least one hidden layer. Each neuron applies an activation function "
            "to learn nonlinear relationships between inputs (word vectors) and outputs (spam/ham). "
            "Thanks to its multiple layers, it can capture complex structures, but it requires "
            "more resources and time to train. It is sensitive to parameters such as the learning "
            "rate, the number of neurons, and the number of iterations.")
        }
    }
    info = info_dict.get(model_name, {})
    st.title(info.get("title", model_name))
    st.header("Description")
    st.write(info.get("desc", ""))
    if "formula" in info:
        st.latex(info["formula"])


def model_page(model_name, vectorizer, models, nb_info, X_test, y_test, df, spam_count, ham_count, p_spam, p_ham):
    st.title(f"Spam Detection System - {model_name}")
    option = st.radio("Choose page", ["INFO", "DATA", "TEST", "MANUAL INPUT"])
    if option == "INFO":
        model_info(model_name)
    elif option == "DATA":
        datashow(df, spam_count, ham_count, p_spam, p_ham)
    elif option == "TEST":
        if st.button("Run Test on Test Set"):
            with st.spinner("Testing..."):
                if model_name == "Naive Bayes":
                    acc, prec, rec, f1 = run_test(None, "Naive Bayes", X_test, y_test, vectorizer, nb_info)
                else:
                    model = models[model_name]
                    acc, prec, rec, f1 = run_test(model, model_name, X_test, y_test, vectorizer)
                st.write(f"**Accuracy:** {acc:.2%}")
                st.write(f"**Precision (spam):** {prec:.2%}")
                st.write(f"**Recall (spam):** {rec:.2%}")
                st.write(f"**F1-score (spam):** {f1:.2%}")
    else:  
        user_input = st.text_area("Enter a message to classify:")
        if st.button("Classify"):
            if user_input.strip():
                if model_name == "Naive Bayes":
                    pred = predict_naive_bayes(user_input, nb_info)
                else:
                    model = models[model_name]
                    x_vect = vectorizer.transform([user_input])
                    pred = model.predict(x_vect)[0]
                st.success(f"Prediction: **{pred.upper()}**")
            else:
                st.warning("Please enter a message.")
    if st.button("Back to Main"):
        st.session_state.syst = None


def gmail_page(vectorizer, models, nb_info):
    st.title("Gmail Spam Checker")
    st.write("Send an email to **python.test1207@gmail.com** and enter your address below.")
    user_email = st.text_input("Your email address:").strip()
    if st.button("Check for new email"):
        if not user_email:
            st.error("Please enter your email.")
            return

        try:
            gmail_user = st.secrets["gmail_user"]
            gmail_password = st.secrets["gmail_password"]
        except KeyError:
            st.error("Gmail credentials not found in secrets. Please configure .streamlit/secrets.toml")
            return

        st.info("Waiting for email... (checking every 5 seconds for up to 1 minute)")
        found = False
        with MailBox("imap.gmail.com").login(gmail_user, gmail_password, "Inbox") as mb:
            for attempt in range(12): 
                for msg in mb.fetch(limit=1, reverse=True, mark_seen=True):
                    if msg.from_ == user_email:
                        found = True
                        st.success("Email found! Analyzing...")
                        text = msg.text or msg.html or ""
                        if not text:
                            st.warning("Email has no text content.")
                            return

                        x_vect = vectorizer.transform([text])
                        nb_pred = predict_naive_bayes(text, nb_info)
                        rf_pred = models["Random Forest"].predict(x_vect)[0]
                        svm_pred = models["SVM"].predict(x_vect)[0]
                        lr_pred = models["Logistic Regression"].predict(x_vect)[0]
                        mlp_pred = models["MLPClassifier"].predict(x_vect)[0]

                        votes = [nb_pred, rf_pred, svm_pred, lr_pred, mlp_pred]
                        spam_votes = votes.count('spam')
                        ham_votes = votes.count('ham')
                        final = "SPAM" if spam_votes > ham_votes else "HAM"

                        result_message = f"""
Bonjour,

Nous avons bien reçu votre email et l'avons analysé à l'aide de plusieurs modèles de détection automatique de spam, notamment :

- Naive Bayes
- Random Forest
- Support Vector Machine (SVM)
- Régression Logistique
- MLPClassifier (réseau de neurones)

Résultat global :

Après comparaison, la majorité des modèles ont classé votre message comme : {final}

Résumé :
- Naive Bayes : {nb_pred}
- Random Forest : {rf_pred}
- SVM : {svm_pred}
- Régression Logistique : {lr_pred}
- MLPClassifier : {mlp_pred}

---

Ces modèles analysent automatiquement le contenu de votre message (mots-clés, structure, fréquence...) pour estimer la probabilité qu'il s'agisse d'un message indésirable.

Si vous pensez que ce résultat est incorrect, n'hésitez pas à reformuler le contenu de votre message pour éviter certains termes sensibles.

Merci d'avoir utilisé notre système de détection de spam.

Bien cordialement,
Votre système de filtrage automatique
"""
                        msg = MIMEText(result_message, "plain", "utf-8")
                        msg["Subject"] = "Résultat de l'analyse"
                        msg["From"] = gmail_user
                        msg["To"] = user_email
                        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                            server.login(gmail_user, gmail_password)
                            server.sendmail(gmail_user, [user_email], msg.as_string())
                        st.success("Analysis complete! Check your inbox for the result.")
                        break
                if found:
                    break
                time.sleep(5)
        if not found:
            st.error("No email from that address found within 1 minute. Please try again.")
    if st.button("Back to Main"):
        st.session_state.syst = None


def main_page(df, spam_count, ham_count, p_spam, p_ham):
    st.title("Spam Detection System")
    st.subheader("What is a spam checker?")
    st.write("A spam checker is a tool that analyzes the content, structure, and technical parameters of your emails "
             "to identify potential issues that might cause them to be flagged as spam. By evaluating factors such as "
             "keywords, formatting, and authentication protocols like SPF, DKIM, and DMARC, and monitoring the spam score, "
             "it ensures your emails meet industry standards and deliverability best practices. The goal is to protect you "
             "from unwanted messages.")
    st.subheader("Choose a system:")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        if st.button("Naive Bayes"):
            st.session_state.syst = "Naive Bayes"
    with col2:
        if st.button("Random Forest"):
            st.session_state.syst = "Random Forest"
    with col3:
        if st.button("SVM"):
            st.session_state.syst = "SVM"
    with col4:
        if st.button("Logistic Regression"):
            st.session_state.syst = "Logistic Regression"
    with col5:
        if st.button("MLPClassifier"):
            st.session_state.syst = "MLPClassifier"
    st.subheader("Or test with your Gmail:")
    if st.button("Gmail Test"):
        st.session_state.syst = "gmail"


def main():
    vectorizer, models, nb_info, X_test, y_test, X_train, y_train = train_models()
    df = load_data()
    spam_count = len(X_train[y_train == 'spam'])
    ham_count = len(X_train[y_train == 'ham'])
    p_spam = spam_count / len(X_train)
    p_ham = ham_count / len(X_train)

    if 'syst' not in st.session_state:
        st.session_state.syst = None

    if st.session_state.syst is None:
        main_page(df, spam_count, ham_count, p_spam, p_ham)
    elif st.session_state.syst == "gmail":
        gmail_page(vectorizer, models, nb_info)
    else:
        model_page(st.session_state.syst, vectorizer, models, nb_info, X_test, y_test,
                   df, spam_count, ham_count, p_spam, p_ham)

if __name__ == "__main__":
    main()