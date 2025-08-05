import random
import json
import os

# Sample templates for generating synthetic data
HUMAN_TEMPLATES = [
    # Personal experiences with variations
    [
        "So I was walking to the store yesterday and you won't believe what happened.",
        "I saw my old friend from high school! Haven't seen them in years.",
        "We ended up chatting for like 20 minutes. It was crazy.",
        "Anyway, I totally forgot what I went to the store for lol."
    ],
    [
        "Ugh, today was such a long day at work.",
        "My boss kept asking for changes to the report. Must have revised it 5 times!",
        "Finally got it done though. Time for some Netflix and chill.",
        "Anyone else feel like Fridays are getting longer?"
    ],
    [
        "Just tried that new restaurant downtown... honestly? Not that impressed.",
        "The pasta was okay but nothing special. And don't get me started on the service!",
        "Waited 45 mins for our food. My friend's dish came out cold.",
        "Probably won't go back tbh. Too many other good places to eat."
    ],
    [
        "Can't sleep again tonight. Brain won't shut off.",
        "Keep thinking about that presentation tomorrow. What if I mess up?",
        "I practiced like a million times but still nervous af.",
        "Maybe I'll make some tea or something..."
    ],
    [
        "My dog did the funniest thing today omg",
        "He somehow got into the pantry while I was on a call",
        "Found him sitting there covered in flour looking so guilty 😂",
        "Took forever to clean up but couldn't even be mad at that face"
    ]
]

AI_TEMPLATES = [
    # Structured, informative content
    [
        "Artificial intelligence has revolutionized numerous industries in recent years.",
        "Machine learning algorithms enable computers to learn from data without explicit programming.",
        "Deep learning, a subset of machine learning, uses neural networks with multiple layers.",
        "These technologies have applications in healthcare, finance, transportation, and entertainment."
    ],
    [
        "Climate change represents one of the most significant challenges facing humanity today.",
        "Rising global temperatures are causing melting ice caps, rising sea levels, and extreme weather events.",
        "Scientists recommend reducing greenhouse gas emissions to mitigate these effects.",
        "Renewable energy sources such as solar and wind power offer promising solutions."
    ],
    [
        "Regular exercise provides numerous benefits for both physical and mental health.",
        "Cardiovascular activities strengthen the heart and improve circulation throughout the body.",
        "Strength training helps maintain muscle mass and bone density as we age.",
        "Additionally, exercise releases endorphins which can improve mood and reduce stress."
    ],
    [
        "The digital transformation has fundamentally altered how businesses operate globally.",
        "Cloud computing enables organizations to scale resources efficiently and reduce infrastructure costs.",
        "Data analytics provides insights that drive informed decision-making across all departments.",
        "Cybersecurity measures have become essential to protect sensitive information and maintain trust."
    ],
    [
        "Sustainable agriculture practices aim to meet current food needs while preserving resources.",
        "Crop rotation helps maintain soil fertility and reduces the need for chemical fertilizers.",
        "Precision farming uses technology to optimize water usage and minimize environmental impact.",
        "These methods ensure food security for future generations while protecting ecosystems."
    ]
]

def add_variations(text, is_human=True):
    """Add realistic variations to text."""
    if is_human:
        # Add typos occasionally
        if random.random() < 0.1:
            words = text.split()
            if words:
                idx = random.randint(0, len(words)-1)
                word = words[idx]
                if len(word) > 3:
                    # Simple typo: swap two adjacent characters
                    pos = random.randint(0, len(word)-2)
                    word = word[:pos] + word[pos+1] + word[pos] + word[pos+2:]
                    words[idx] = word
                    text = ' '.join(words)
        
        # Add informal elements
        if random.random() < 0.15:
            text = text.replace(".", "...")
        if random.random() < 0.1:
            text = text.replace("!", "!!")
        if random.random() < 0.05:
            text = text.lower()
    
    return text

def generate_samples(num_samples=200):
    """Generate training samples."""
    samples = []
    
    # Generate human samples
    for i in range(num_samples // 2):
        template = random.choice(HUMAN_TEMPLATES)
        sentences = []
        
        # Use 2-4 sentences from template
        num_sentences = random.randint(2, 4)
        start_idx = random.randint(0, len(template) - num_sentences)
        
        for j in range(num_sentences):
            sentence = template[start_idx + j]
            sentence = add_variations(sentence, is_human=True)
            sentences.append(sentence)
        
        text = ' '.join(sentences)
        samples.append({
            'text': text,
            'label': 0,  # 0 for human
            'source': 'human'
        })
    
    # Generate AI samples
    for i in range(num_samples // 2):
        template = random.choice(AI_TEMPLATES)
        sentences = []
        
        # Use 2-4 sentences from template
        num_sentences = random.randint(2, 4)
        start_idx = random.randint(0, len(template) - num_sentences)
        
        for j in range(num_sentences):
            sentence = template[start_idx + j]
            sentence = add_variations(sentence, is_human=False)
            sentences.append(sentence)
        
        text = ' '.join(sentences)
        samples.append({
            'text': text,
            'label': 1,  # 1 for AI
            'source': 'ai'
        })
    
    # Shuffle samples
    random.shuffle(samples)
    
    return samples

def main():
    print("Generating synthetic training data...")
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Generate training and test sets
    train_samples = generate_samples(300)
    test_samples = generate_samples(100)
    
    # Save to JSON files
    with open('data/train_data.json', 'w') as f:
        json.dump(train_samples, f, indent=2)
    
    with open('data/test_data.json', 'w') as f:
        json.dump(test_samples, f, indent=2)
    
    print(f"Generated {len(train_samples)} training samples")
    print(f"Generated {len(test_samples)} test samples")
    print("Data saved to data/train_data.json and data/test_data.json")

if __name__ == "__main__":
    main()