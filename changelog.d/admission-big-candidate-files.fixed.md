Admit candidate files over 1 MB: the live admission reads them by the Git blob ID of their tree entry and checks the hash, because GitHub's contents API returns no text for them.
