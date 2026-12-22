"""Place Anthropic interview transcripts onto the dods-pub-dialogue report pipeline.

Modules:
    dods       read extraction/embedding settings (and its stores) from a dods-pub-dialogue checkout
    themes     the paper's themes: from the dods stores, or a bundle from any run for trialling
    access     read the interview release and split interviews into question sections
    extract    phrase extraction via vongole (as the report pipeline does) and embedding
    secrets    API key from environment, .env or getpass (never hard-coded)
    place      assign phrases to the report pipeline's frozen clusters; sanity checks
    compare    cluster/lens shares, cross-cutting share, EMD distance map
    quotes     candidate quotes per cluster/lens, and far-from-report themes
    linked     explicit benefit-concern links, evidence checks, lens matrix, validation
"""

__version__ = "0.1.0"
