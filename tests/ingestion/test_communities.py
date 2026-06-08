from graphrag_compare.ingestion.communities import detect_communities, CommunityGraph


def _make_graph() -> CommunityGraph:
    return CommunityGraph(
        nodes=["A", "B", "C", "D", "E", "F"],
        edges=[
            ("A", "B"), ("B", "C"), ("A", "C"),
            ("D", "E"), ("E", "F"), ("D", "F"),
            ("C", "D"),
        ],
    )


def test_detect_communities_returns_at_least_two():
    graph = _make_graph()
    communities = detect_communities(graph)
    assert len(communities) >= 2


def test_every_node_belongs_to_a_community():
    graph = _make_graph()
    communities = detect_communities(graph)
    all_members = {m for c in communities for m in c.member_entity_ids}
    assert all_members == set(graph.nodes)


def test_community_ids_are_unique():
    graph = _make_graph()
    communities = detect_communities(graph)
    ids = [c.community_id for c in communities]
    assert len(ids) == len(set(ids))


def test_single_node_graph():
    graph = CommunityGraph(nodes=["solo"], edges=[])
    communities = detect_communities(graph)
    assert len(communities) == 1
    assert communities[0].member_entity_ids == ["solo"]


# Task 9: Community summarizer tests
from graphrag_compare.ingestion.communities import CommunitySummarizer
from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Community, Entity


def test_summarizer_adds_summary_to_community():
    llm = FakeLLM(responses=["This community includes Marvel heroes and directors."])
    summarizer = CommunitySummarizer(llm=llm)
    community = Community(
        community_id="c0",
        level=0,
        member_entity_ids=["person:nolan", "movie:inception"],
    )
    entities = [
        Entity(entity_id="person:nolan", name="Christopher Nolan", type="Person"),
        Entity(entity_id="movie:inception", name="Inception", type="Movie"),
    ]
    result = summarizer.summarize(community, entities)
    assert result.summary != ""
    assert isinstance(result.summary, str)


def test_summarizer_returns_community_with_summary():
    llm = FakeLLM(responses=["A group of sci-fi films."])
    summarizer = CommunitySummarizer(llm=llm)
    community = Community(community_id="c1", level=0, member_entity_ids=["movie:inception"])
    result = summarizer.summarize(community, [])
    assert result.community_id == "c1"
    assert result.summary == "A group of sci-fi films."
