import csv, os, math, random, time
from collections import defaultdict
import wikipedia

# ---------- FILE SETUP ----------
file_path = "brain.csv"
wiki_cache_path = "wiki_cache.csv"

# Initialize CSVs
if not os.path.exists(file_path):
    with open(file_path,"w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input","response","weight"])

if not os.path.exists(wiki_cache_path):
    with open(wiki_cache_path,"w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query","summary"])

# ---------- MEMORY ----------
memory = {}
weights = {}
vectors = {}
context = defaultdict(str)
wiki_cache = {}

# ---------- TEXT PROCESSING ----------
synonyms = {
    "hi":"hello","hey":"hello","hello":"hello",
    "plus":"+","add":"+","sum":"+","minus":"-","subtract":"-",
    "times":"*","multiply":"*","divided":"/","over":"/",
    "factorial":"factorial","percent":"%","percentage":"%","equals":"equal to","power":"**"
}

def clean(text):
    return text.lower().replace("?","").replace("!","").replace(".","").strip()

def normalize(text):
    return " ".join([synonyms.get(w,w) for w in text.split()])

def text_to_vector(text):
    vec = defaultdict(int)
    for word in text.split():
        vec[word]+=1
    return vec

def cosine_similarity(v1,v2):
    dot=sum(v1[w]*v2.get(w,0) for w in v1)
    mag1=math.sqrt(sum(v1[w]**2 for w in v1))
    mag2=math.sqrt(sum(v2[w]**2 for w in v2))
    if mag1*mag2==0: return 0
    return dot/(mag1*mag2)

# ---------- LOAD / SAVE ----------
def load_memory():
    if os.path.exists(file_path) and os.path.getsize(file_path)>0:
        with open(file_path,newline="") as f:
            reader = csv.reader(f)
            next(reader,None)
            for row in reader:
                if len(row) >= 2:
                    inp = row[0]
                    resp = row[1]

                    # FIX: safe weight handling
                    try:
                        w = float(row[2]) if len(row) >= 3 else 1.0
                    except:
                        w = 1.0

                    memory[inp] = resp
                    weights[inp] = w
                    vectors[inp] = text_to_vector(inp)

def save_memory():
    with open(file_path,"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["input","response","weight"])
        for k,v in memory.items():
            writer.writerow([k,v,weights.get(k,1.0)])

def load_wiki_cache():
    if os.path.exists(wiki_cache_path) and os.path.getsize(wiki_cache_path)>0:
        with open(wiki_cache_path,newline="") as f:
            reader = csv.reader(f)
            next(reader,None)
            for row in reader:
                if len(row)>=2:
                    wiki_cache[row[0]]=row[1]

def save_wiki_cache():
    with open(wiki_cache_path,"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["query","summary"])
        for k,v in wiki_cache.items():
            writer.writerow([k,v])

# ---------- LEARNING ----------
def learn(inp,resp,confidence=1.0):
    key=normalize(inp)
    memory[key]=resp
    weights[key]=confidence
    vectors[key]=text_to_vector(key)
    save_memory()

# ---------- FIND BEST MATCH ----------
def find_best(text):
    best_score = 0
    best_response = None
    text_vec = text_to_vector(text)
    for k, v in memory.items():
        vec = vectors.get(k, {})
        score = cosine_similarity(text_vec, vec) * weights.get(k, 1)
        if score > best_score:
            best_score = score
            best_response = v
    return best_response, best_score

# ---------- ENGINES ----------
def math_engine(text):
    try:
        t=text.replace("^","**")
        if "factorial" in t:
            n=int([s for s in t.split() if s.isdigit()][0])
            return f"The factorial of {n} is {math.factorial(n)}"
        if "%" in t:
            nums=[int(s) for s in t.split() if s.isdigit()]
            if len(nums)>=2: return f"{nums[0]}% of {nums[1]} is {nums[1]*nums[0]/100}"
        if "gcd" in t:
            nums=[int(s) for s in t.split() if s.isdigit()]
            if len(nums)>=2: return f"GCD is {math.gcd(nums[0],nums[1])}"
        if "lcm" in t:
            nums=[int(s) for s in t.split() if s.isdigit()]
            if len(nums)>=2: return f"LCM is {nums[0]*nums[1]//math.gcd(nums[0],nums[1])}"
        if "sin" in t or "cos" in t or "tan" in t:
            num=float([s for s in t.split() if s.replace(".","").isdigit()][0])
            if "sin" in t: return f"sin({num})={math.sin(math.radians(num)):.4f}"
            if "cos" in t: return f"cos({num})={math.cos(math.radians(num)):.4f}"
            if "tan" in t: return f"tan({num})={math.tan(math.radians(num)):.4f}"
        if "log" in t:
            num=float([s for s in t.split() if s.replace(".","").isdigit()][0])
            return f"log({num})={math.log(num):.4f}"
        if "exp" in t:
            num=float([s for s in t.split() if s.replace(".","").isdigit()][0])
            return f"exp({num})={math.exp(num):.4f}"
        allowed="0123456789+-*/(). "
        expr="".join([c for c in t if c in allowed])
        if expr: return f"The answer is {eval(expr)}"
    except: return None

def logic_engine(text):
    nums=[int(s) for s in text.split() if s.isdigit()]
    if "greater than" in text and len(nums)>=2: return f"{nums[0]} is {'greater' if nums[0]>nums[1] else 'not greater'} than {nums[1]}"
    if "less than" in text and len(nums)>=2: return f"{nums[0]} is {'less' if nums[0]<nums[1] else 'not less'} than {nums[1]}"
    if "equal to" in text and len(nums)>=2: return f"{nums[0]} is {'equal' if nums[0]==nums[1] else 'not equal'} to {nums[1]}"
    if "max" in text and nums: return f"The maximum is {max(nums)}"
    if "min" in text and nums: return f"The minimum is {min(nums)}"
    return None

def emotion_engine(text):
    sad=["sad","unhappy","upset","depressed"]
    happy=["happy","glad","joy","excited"]
    greet=["hi","hello","hey"]
    text=text.lower()
    if any(k in text for k in sad): return random.choice(["I'm here to cheer you up!","Everything will be okay!"])
    if any(k in text for k in happy): return random.choice(["Yay! That's awesome!","I'm glad!"])
    if any(k in text for k in greet): return random.choice(["Hello!","Hi there!"])
    return None

def built_in(text):
    if "time" in text: return "It's "+time.strftime("%H:%M")
    if "date" in text: return "Today is "+time.strftime("%d %B %Y")
    if "day" in text: return "Today is "+time.strftime("%A")
    return None

def wiki_engine(text):
    # Check cache first
    if text in wiki_cache:
        return wiki_cache[text]
    try:
        if any(kw in text.lower() for kw in ["who","what","when","where","tell me about","define","meaning of"]):
            summary = wikipedia.summary(text, sentences=2)
            wiki_cache[text]=summary
            save_wiki_cache()
            return summary
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Multiple possibilities: {', '.join(e.options[:5])} ..."
    except wikipedia.exceptions.PageError:
        return "Sorry, I couldn't find that on Wikipedia."
    except:
        return None
    return None

# ---------- SELF-LEARNING SIMULATION ----------
def simulate_self_learning(examples,iterations=5000):
    print("Starting ultra-intelligent self-learning...")
    for i in range(iterations):
        inp,correct=random.choice(examples)
        response=math_engine(inp) or logic_engine(inp) or built_in(inp) or emotion_engine(inp) or wiki_engine(inp) or find_best(normalize(inp))[0]
        # Reinforce learning
        if response!=correct:
            candidate=[response,correct][random.randint(0,1)]
            learn(inp,candidate,confidence=random.uniform(0.5,2.0))
        else:
            key=normalize(inp)
            weights[key]=weights.get(key,1.0)*1.05
        # Prune memory periodically
        if i%100==0:
            for k in list(memory.keys()):
                if weights.get(k,1)<0.2:
                    memory.pop(k)
                    weights.pop(k)
                    vectors.pop(k,None)
        if i%200==0: print(f"Iteration {i} complete")
    print("Self-learning complete! Atlas is now smarter and evolving.")

# ---------- EXAMPLES ----------
examples=[
    ("Hi","Hello!"),
    ("Hello","Hi!"),
    ("What is 2 plus 2?","The answer is 4"),
    ("Factorial of 5","The factorial of 5 is 120"),
    ("I am sad","I'm here to cheer you up!"),
    ("Turn on the light","Light turned on."),
    ("Turn off the light","Light turned off."),
    ("Play music","Playing music now."),
    ("Stop music","Music stopped."),
    ("What is 10% of 200?","10% of 200 is 20.0"),
    ("Is 5 greater than 3?","5 is greater than 3"),
    ("Sin 90","sin(90)=1.0"),
    ("Cos 0","cos(0)=1.0"),
    ("Quadratic 1 0 -1","Roots: 1.0, -1.0")
]

# ---------- LOAD MEMORY ----------
load_memory()
load_wiki_cache()
simulate_self_learning(examples,iterations=5000)

# ---------- CHAT LOOP ----------
print("Atlas: Ready to chat!")
while True:
    user=input("You: ")
    text=normalize(clean(user))
    response = math_engine(text) or logic_engine(text) or built_in(text) or emotion_engine(text) or wiki_engine(text) or find_best(text)[0]
    if not response:
        print("Atlas: I don't know yet. Teach me!")
        new=input("Teach response: ")
        learn(text,new)
        continue
    print("Atlas:",response)