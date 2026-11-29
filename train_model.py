from pathlib import Path
import pickle
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATASET_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
)
BASE_DIR = Path(__file__).resolve().parent


def clean_text(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation/digits, and removing stopwords."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def build_fallback_dataset() -> pd.DataFrame:
    """Create a synthetic fallback dataset with 50 spam and 50 ham messages."""
    spam_samples = [
        "Congratulations! You won a $1000 Walmart gift card. Click now to claim your prize!",
        "URGENT! Your bank account has been suspended. Verify your details immediately.",
        "Free entry in 2 a weekly competition to win FA Cup final tickets! Text WIN to 80086.",
        "You have been selected for a cash prize of $5000! Call 09061701461 now.",
        "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!",
        "Get a FREE iPhone 15 today! Limited time offer, click the link to claim.",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 and send to 87575.",
        "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!",
        "PRIVATE! Your 2004 Account Statement for 07742676969 shows 786 unredeemed Bonus Points.",
        "Loan approved! Borrow up to $10,000 with 0% interest. Apply online now.",
        "Hot singles in your area want to meet tonight! Reply YES to connect now.",
        "Claim your free ringtone now by replying RING to 88899. T&Cs apply.",
        "Alert: Unusual login detected on your PayPal account. Confirm identity now.",
        "You are a winner! Reply CLAIM to collect your £1000 cash bonus today.",
        "Special promotion! Buy 1 get 3 free prescription pills with discreet shipping.",
        "Earn $500 per day working from home! No experience needed, register today.",
        "Final notice: Your car warranty is about to expire. Call 800-555-0199 now.",
        "Txt STOP to 89545 to opt out of our exclusive mobile casino bonus offers.",
        "Win a luxury holiday to Dubai! Text HOLIDAY to 82222. Cost £1.50 per msg.",
        "Your mobile number has won £2000 in the UK National Lottery draw!",
        "Get cheap meds online without prescription. Huge discount for 24 hours only!",
        "Exclusive deal! Click bit.ly/freecash to claim your instant crypto bonus.",
        "Congratulations! Your email won $2,500,000 in the International Sweepstakes.",
        "Act fast! Only 2 spots left to double your Bitcoin investment overnight.",
        "FreeMsg: Why haven't you replied to my text? I'm waiting, call 09050000332.",
        "IRS Notice: You owe back taxes. Pay immediately via gift card to avoid arrest.",
        "Package delivery failed! Update your shipping address and pay $2 fee here.",
        "Reply WIN to 85555 to enter our weekly £500 shopping spree giveaway.",
        "Your Netflix subscription failed! Update your credit card details immediately.",
        "Make fast money online! Join our VIP trading group for guaranteed profits.",
        "Text LOVE to 80011 for secret admirer messages. £1.50/msg received.",
        "You have 1 new voicemail from an unknown number. Dial *99 to listen now.",
        "Limited time offer: Lose 20 pounds in 10 days with this miracle pill!",
        "Bank Alert: Your debit card is locked. Verify PIN at secure-bank-login.info.",
        "Congratulations! You qualify for a free solar panel grant. Click to claim.",
        "Win a brand new Samsung Galaxy! Answer 3 quick questions to enter now.",
        "Cash advance approved! Get $3000 deposited to your account within 1 hour.",
        "Your Amazon order #99482 is on hold. Confirm payment information immediately.",
        "Join our adult chat line now! Call 09098765432, calls cost £1.50 per minute.",
        "FREE bonus spins waiting for you! Deposit £10 and get £100 free casino credit.",
        "Important security alert: Someone tried to access your Apple ID. Reset now.",
        "You have been chosen to test a new iPad and keep it for free! Click here.",
        "Text CASH to 60123 for an instant £250 payday loan with no credit check.",
        "VIP offer: Get 90% off designer watches today only! Shop at luxury-deals.biz.",
        "URGENT! Reply with your OTP code to prevent your WhatsApp account closure.",
        "Congrats! Your phone number was randomly picked for a $500 Target voucher.",
        "Boost your credit score by 200 points in 7 days! Call our toll-free hotline.",
        "FreeMsg: You have been subscribed to Daily Horoscopes at £4.50 per week.",
        "Mystery shopper needed! Earn £300 weekly evaluating local retail stores.",
        "Double your salary with this automated AI crypto bot! Sign up free now.",
    ]

    ham_samples = [
        "Hey, are we still meeting for lunch at 12:30 today?",
        "I'll call you back after my meeting finishes around 3pm.",
        "Can you pick up some milk and bread on your way home?",
        "Happy birthday! Hope you have a wonderful day with family and friends.",
        "Please send me the updated slides before tomorrow morning's review.",
        "Running 10 minutes late because of traffic, see you soon!",
        "Did you finish reading the chapter for Monday's seminar?",
        "Thanks for helping me move those boxes yesterday, really appreciate it.",
        "What time does the train leave from central station tonight?",
        "Let's grab coffee this weekend if you're free on Saturday.",
        "Mom asked if you're coming over for dinner this Sunday.",
        "I left my jacket at your place last night, can I grab it tomorrow?",
        "Just landed safely at the airport, waiting for my luggage now.",
        "Could you check if the report numbers match the Q3 spreadsheet?",
        "Good morning! Don't forget we have a dentist appointment at 4.",
        "Sorry I missed your call earlier, I was in the shower.",
        "The project deadline has been moved to next Friday.",
        "Are you bringing your laptop to the study session at the library?",
        "I made extra pasta for dinner if you want to stop by.",
        "Let me know when you get home safely.",
        "Congratulations on passing your driving test! So proud of you.",
        "Can you remind me what the Wi-Fi password is for the guest network?",
        "We decided to watch the evening movie instead of the afternoon one.",
        "Please review the pull request when you have a spare moment.",
        "My phone battery is at 3%, I'll text you once I plug it in.",
        "Do you want to split a cab to the conference venue tomorrow?",
        "I put the signed forms on your desk this morning.",
        "Let's reschedule our sync to Thursday afternoon if that works for you.",
        "Have a great weekend and enjoy your trip to the mountains!",
        "The weather looks great today, want to go for a walk in the park?",
        "I ordered the replacement charger and it should arrive by Wednesday.",
        "Thank you for sending over the notes from yesterday's lecture.",
        "Wait for me outside the main entrance, I'm just walking down the stairs.",
        "Did you hear back from the landlord about fixing the kitchen sink?",
        "I'll bring dessert to the potluck, what else do we need?",
        "Just checking in to see how you're feeling today.",
        "Our team won the intramural basketball game by four points!",
        "Can you forward me the receipt for the hotel booking?",
        "I'm at the grocery store now, do we need anything besides eggs?",
        "Take care and get plenty of rest so you feel better soon.",
        "The printer on the second floor is out of paper again.",
        "Sure, that sounds like a solid plan. See you at the office.",
        "I'll upload the photos from our hike to the shared album tonight.",
        "Remember to bring an umbrella, the forecast says rain after 5pm.",
        "What did the professor say about the final exam format?",
        "Thanks for the quick turnaround on the design feedback.",
        "I'm cooking dinner right now, call you in about half an hour.",
        "Let's double check the flight boarding time before leaving for the airport.",
        "Nice talking to you earlier, let's catch up properly next week.",
        "Your parcel from the bookstore is waiting at the front reception desk.",
    ]

    rows = [("spam", msg) for msg in spam_samples] + [("ham", msg) for msg in ham_samples]
    return pd.DataFrame(rows, columns=["label", "message"])


def load_dataset() -> pd.DataFrame:
    """Load the SMS spam dataset from URL, falling back to a saved synthetic dataset on error."""
    try:
        df = pd.read_csv(DATASET_URL, sep="\t", header=None, names=["label", "message"])
        print(f"Loaded dataset from URL ({len(df)} rows).")
        return df
    except Exception as exc:
        print(f"Dataset download failed ({exc}). Generating synthetic fallback dataset...")
        df = build_fallback_dataset()
        fallback_path = BASE_DIR / "fallback_sms.tsv"
        df.to_csv(fallback_path, sep="\t", header=False, index=False)
        print(f"Saved fallback dataset ({len(df)} rows) to {fallback_path}.")
        return df


def main() -> None:
    df = load_dataset()
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["clean_message"] = df["message"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label"],
        test_size=0.2,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall   : {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1 Score : {f1:.4f} ({f1 * 100:.2f}%)")

    model_path = BASE_DIR / "model.pkl"
    vectorizer_path = BASE_DIR / "vectorizer.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    print("Model saved successfully")


if __name__ == "__main__":
    main()
