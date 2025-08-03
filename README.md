📮 Spam Mail Detector
Teach your computer to spot annoying spam messages—just like a superhero! This project uses real SMS data, clever text analysis, and machine learning to automatically tell spam from normal (ham) messages. It’s fast, simple, and even gives you pretty graphs to show off your results.

🚀 What does this project do?
Reads thousands of real SMS messages labeled as "spam" or "ham."

Learns the difference between junk (spam) and normal (ham) messages.

Predicts if a new message is spam or not in a flash.

Shows cool charts including:

Pie chart for spam/ham distribution

Confusion matrix (see how good the model is!)

Detailed classification metrics

🛠️ How to Run (Step-by-Step)
Download the SMS Spam Dataset:

Get spam.csv from Kaggle

Place spam.csv in your project folder.

Install the required Python libraries:

You can run:

bash
pip install -r requirements.txt
or just install them directly:

bash
pip install pandas scikit-learn matplotlib seaborn
Run the program:

bash
python spam_detector.py
See your results!

You’ll get a pie chart of spam/ham messages.

Evaluation results (accuracy, precision, recall, confusion matrix) in your terminal.

A colored matrix showing model performance.

You can even enter your own message and see if it’s spam or not!

👀 Example Output
![Pie Chart: Spam vs Ham Distribution: Classifier Performance add screenshot images here from your results if you want—just upload them to GitHub, click in the README and use "Add image".)

🧠 How does it work? (TL;DR)
Loads your labeled messages and cleans them up.

Turns each message into a set of numbers (using TF-IDF).

Trains a Naive Bayes model to tell the difference.

Checks how good it is (usually over 95% accurate—super smart!).

Lets you try your own spammy or friendly messages and see the result.

✨ Why is this awesome?
Automatic: No more manual checking for spam!

Fast: Can scan thousands of messages instantly.

Visual: See results with clear, colorful graphs.

Handy for learning: Great intro to machine learning and text classification.

📦 Requirements
Python 3.7 or later

Libraries:

pandas

scikit-learn

matplotlib

seaborn

Just use pip install -r requirements.txt (see the file in this repo).

📚 Files in this project
spam_detector.py — main code

spam.csv — SMS dataset (download this yourself)

requirements.txt — needed Python libraries

README.md — this file

🎉 Author & Attribution
Made with Python, pandas, and 💙 by a creative CodeXintern intern.

Feel free to fork, extend, or just show off your accuracy score!

Good luck keeping your inbox squeaky clean! 🧹✉️