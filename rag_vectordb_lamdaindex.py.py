# %%
import kagglehub

# Download latest version
path = kagglehub.dataset_download("sergeguillemart/drugbank")

print("Path to dataset files:", path)

# %%
import xml.etree.ElementTree as ET


# %%
def parse_drugbank_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    ns = {"db": "http://www.drugbank.ca"}

    drugs = []

    for drug in root.findall("db:drug", ns):
        name = drug.findtext("db:name", default="", namespaces=ns)

        interactions = []
        interactions_node = drug.find("db:drug-interactions", ns)

        if interactions_node is not None:
            for inter in interactions_node.findall("db:drug-interaction", ns):
                inter_name = inter.findtext(
                    "db:name", default="", namespaces=ns
                )
                if inter_name:
                    interactions.append(inter_name)

        drugs.append({
            "drug": name,
            "interacts_with": interactions
        })

    return drugs


# %%
drugbank_data = parse_drugbank_xml("drugbank/drugbank.xml")

print(drugbank_data[:3])


# %%
import networkx as nx
def build_drug_graph(drugbank_data):
    G = nx.DiGraph()

    for entry in drugbank_data:
        drug = entry["drug"]
        for other in entry["interacts_with"]:
            G.add_edge(drug, other, relation="INTERACTS_WITH")

    return G


# %%
drug_graph = build_drug_graph(drugbank_data)

# %%
def get_drug_interactions(drug_name, G):
    if drug_name not in G:
        return []

    return [
        f"{drug_name} interacts with {nbr}"
        for nbr in G.successors(drug_name)
    ]


# %%
print(get_drug_interactions("Metformin", drug_graph)[:5])


