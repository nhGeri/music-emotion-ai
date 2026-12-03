"""Nevek és címkék magyarul és angolul – az app és a riportok közös forrása."""

CLUSTER_NAMES = {
    1: "Magabiztos, lendületes",
    2: "Vidám, barátságos",
    3: "Melankolikus, elgondolkodtató",
    4: "Humoros, szeszélyes",
    5: "Agresszív, feszült",
}
SHORT_NAMES = {1: "Magabiztos", 2: "Vidám", 3: "Melankolikus", 4: "Humoros", 5: "Agresszív"}

CLUSTER_NAMES_EN = {
    1: "Confident, rousing",
    2: "Cheerful, good-natured",
    3: "Melancholic, wistful",
    4: "Humorous, whimsical",
    5: "Aggressive, tense",
}
SHORT_NAMES_EN = {1: "Confident", 2: "Cheerful", 3: "Melancholic", 4: "Humorous", 5: "Aggressive"}

# Az adatbázis 28 alkategóriája: eredeti címke → (magyar, angol)
SUBCATEGORY_NAMES = {
    "Passionate": ("szenvedélyes", "passionate"), "Confident": ("magabiztos", "confident"),
    "Rousing": ("lelkesítő", "rousing"), "Boisterous": ("harsány", "boisterous"), "Rowdy": ("féktelen", "rowdy"),
    "Amiable-good natured": ("barátságos", "good-natured"), "Sweet": ("kedves", "sweet"),
    "Rollicking": ("pajkos", "rollicking"), "Cheerful": ("vidám", "cheerful"), "Fun": ("szórakoztató", "fun"),
    "Literate": ("elmélkedő", "literate"), "Bittersweet": ("keserédes", "bittersweet"),
    "Autumnal": ("borongós", "autumnal"), "Brooding": ("merengő", "brooding"),
    "Wistful": ("vágyakozó", "wistful"), "Poignant": ("megindító", "poignant"),
    "Campy": ("giccses", "campy"), "Wry": ("fanyar", "wry"), "whimsical": ("szeszélyes", "whimsical"),
    "Witty": ("szellemes", "witty"), "Silly": ("bolondos", "silly"), "Humorous": ("humoros", "humorous"),
    "Visceral": ("zsigeri", "visceral"), "Tense - Anxious": ("feszült", "tense"),
    "Volatile": ("robbanékony", "volatile"), "Fiery": ("tüzes", "fiery"),
    "Intense": ("intenzív", "intense"), "Agressive": ("agresszív", "aggressive"),
}
SUBCATEGORIES = {key: hu for key, (hu, _) in SUBCATEGORY_NAMES.items()}

# Klaszterenkénti színek az ábrákhoz (rögzített sorrend, a szín a klaszterhez tartozik)
CLUSTER_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e34948"}

# Szemléltető pozitivitás (valencia) klaszterenként a hangulattérképhez: −1 szomorú … +1 vidám.
# Nem mért érték, csak elhelyezés: a klaszterek leírásából következik.
VALENCE = {1: 0.35, 2: 0.85, 3: -0.75, 4: 0.55, 5: -0.65}

# Az AST (AudioSet) műfajcímkéi: eredeti név → (magyar, angol)
GENRES = {
    "Pop music": ("Pop", "Pop"), "Hip hop music": ("Hiphop", "Hip hop"), "Rock music": ("Rock", "Rock"),
    "Heavy metal": ("Heavy metal", "Heavy metal"), "Punk rock": ("Punk", "Punk"), "Grunge": ("Grunge", "Grunge"),
    "Progressive rock": ("Progresszív rock", "Progressive rock"), "Rock and roll": ("Rock and roll", "Rock and roll"),
    "Psychedelic rock": ("Pszichedelikus rock", "Psychedelic rock"), "Rhythm and blues": ("R&B", "R&B"),
    "Soul music": ("Soul", "Soul"), "Reggae": ("Reggae", "Reggae"), "Country": ("Country", "Country"),
    "Swing music": ("Swing", "Swing"), "Bluegrass": ("Bluegrass", "Bluegrass"), "Funk": ("Funk", "Funk"),
    "Folk music": ("Folk", "Folk"), "Middle Eastern music": ("Közel-keleti", "Middle Eastern"), "Jazz": ("Jazz", "Jazz"),
    "Disco": ("Disco", "Disco"), "Classical music": ("Klasszikus", "Classical"), "Opera": ("Opera", "Opera"),
    "Electronic music": ("Elektronikus", "Electronic"), "House music": ("House", "House"), "Techno": ("Techno", "Techno"),
    "Dubstep": ("Dubstep", "Dubstep"), "Drum and bass": ("Drum and bass", "Drum and bass"),
    "Electronica": ("Electronica", "Electronica"), "Electronic dance music": ("EDM", "EDM"),
    "Ambient music": ("Ambient", "Ambient"), "Trance music": ("Trance", "Trance"),
    "Music of Latin America": ("Latin", "Latin"), "Salsa music": ("Salsa", "Salsa"), "Flamenco": ("Flamenco", "Flamenco"),
    "Blues": ("Blues", "Blues"), "New-age music": ("New age", "New age"), "Vocal music": ("Vokális", "Vocal"),
    "A capella": ("A cappella", "A cappella"), "Afrobeat": ("Afrobeat", "Afrobeat"), "Gospel music": ("Gospel", "Gospel"),
    "Ska": ("Ska", "Ska"), "Independent music": ("Indie", "Indie"), "Soundtrack music": ("Filmzene", "Soundtrack"),
    "Dance music": ("Dance", "Dance"),
}

# Az AST hangszer- és hangzáscímkéi: eredeti név → (magyar, angol)
INSTRUMENTS = {
    "Singing": ("Ének", "Vocals"), "Male singing": ("Férfiének", "Male vocals"), "Female singing": ("Női ének", "Female vocals"),
    "Choir": ("Kórus", "Choir"), "Rapping": ("Rap", "Rap"), "Guitar": ("Gitár", "Guitar"),
    "Electric guitar": ("Elektromos gitár", "Electric guitar"), "Bass guitar": ("Basszusgitár", "Bass guitar"),
    "Acoustic guitar": ("Akusztikus gitár", "Acoustic guitar"), "Steel guitar, slide guitar": ("Slide gitár", "Slide guitar"),
    "Banjo": ("Bendzsó", "Banjo"), "Mandolin": ("Mandolin", "Mandolin"), "Ukulele": ("Ukulele", "Ukulele"),
    "Piano": ("Zongora", "Piano"), "Electric piano": ("Elektromos zongora", "Electric piano"), "Organ": ("Orgona", "Organ"),
    "Hammond organ": ("Hammond-orgona", "Hammond organ"), "Synthesizer": ("Szintetizátor", "Synthesizer"),
    "Harpsichord": ("Csembaló", "Harpsichord"), "Drum kit": ("Dobfelszerelés", "Drum kit"),
    "Drum machine": ("Dobgép", "Drum machine"), "Drum": ("Dob", "Drums"), "Snare drum": ("Pergődob", "Snare drum"),
    "Bass drum": ("Lábdob", "Bass drum"), "Cymbal": ("Cintányér", "Cymbal"), "Hi-hat": ("Lábcin", "Hi-hat"),
    "Tambourine": ("Csörgődob", "Tambourine"), "Marimba, xylophone": ("Xilofon", "Xylophone"),
    "Glockenspiel": ("Harangjáték", "Glockenspiel"), "Vibraphone": ("Vibrafon", "Vibraphone"),
    "Orchestra": ("Zenekar", "Orchestra"), "Brass instrument": ("Rézfúvósok", "Brass"), "Trumpet": ("Trombita", "Trumpet"),
    "Trombone": ("Harsona", "Trombone"), "French horn": ("Kürt", "French horn"), "String section": ("Vonósok", "Strings"),
    "Violin, fiddle": ("Hegedű", "Violin"), "Cello": ("Cselló", "Cello"), "Double bass": ("Nagybőgő", "Double bass"),
    "Flute": ("Fuvola", "Flute"), "Saxophone": ("Szaxofon", "Saxophone"), "Clarinet": ("Klarinét", "Clarinet"),
    "Harp": ("Hárfa", "Harp"), "Harmonica": ("Szájharmonika", "Harmonica"), "Accordion": ("Harmonika", "Accordion"),
    "Bagpipes": ("Duda", "Bagpipes"),
}

# Dalszöveg-témák: angol leírás a nyelvi modellnek → (magyar, angol) címke
THEMES = [
    ("romantic love and being in love", ("Szerelem", "Love")),
    ("heartbreak, breakup and lost love", ("Szakítás", "Heartbreak")),
    ("memories and nostalgia for the past", ("Emlékek", "Memories")),
    ("longing to be somewhere else, wanderlust", ("Elvágyódás", "Longing")),
    ("loneliness and being alone", ("Magány", "Loneliness")),
    ("night, darkness and the moon", ("Éjszaka", "Night")),
    ("partying, dancing and having fun", ("Buli", "Party")),
    ("anger, rage and conflict", ("Harag", "Anger")),
    ("hope and a better future", ("Remény", "Hope")),
    ("death, loss and grief", ("Gyász", "Grief")),
    ("freedom and rebellion", ("Szabadság", "Freedom")),
    ("friendship and togetherness", ("Barátság", "Friendship")),
    ("travel, roads and journeys", ("Utazás", "Journey")),
    ("nature, seasons and weather", ("Természet", "Nature")),
    ("home and family", ("Otthon", "Home")),
    ("money, success and fame", ("Siker", "Success")),
    ("faith, God and spirituality", ("Hit", "Faith")),
    ("war, violence and politics", ("Társadalom", "Society")),
    ("humor, jokes and silly stories", ("Humor", "Humor")),
    ("dreams and fantasy", ("Álmok", "Dreams")),
]

NOTE_NAMES = {"hu": ["C", "Cisz", "D", "Esz", "E", "F", "Fisz", "G", "Asz", "A", "B", "H"],
              "en": ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]}


def cluster_name(cluster: int, lang: str = "hu", short: bool = False) -> str:
    if lang == "en":
        return (SHORT_NAMES_EN if short else CLUSTER_NAMES_EN)[cluster]
    return (SHORT_NAMES if short else CLUSTER_NAMES)[cluster]


def subcategory_name(key: str, lang: str = "hu") -> str:
    hu, en = SUBCATEGORY_NAMES.get(key, (key, key))
    return en if lang == "en" else hu


def key_name(tonic: int, major: bool, lang: str = "hu") -> str:
    note = NOTE_NAMES[lang][tonic]
    if lang == "en":
        return f"{note} {'major' if major else 'minor'}"
    return f"{note}-dúr" if major else f"{note.lower()}-moll"
