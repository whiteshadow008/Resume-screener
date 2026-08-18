import re

text="Check out my github.com/akash here or https://linkedin.com/in/dhanush-1728883 and also linkedin.com/in/someone!"

_GH_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/([^\s/\"'>]+)", re.IGNORECASE)
_LI_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/([^\s/\"'>]+)", re.IGNORECASE)

print(_GH_RE.search(text).group(0))
print(_LI_RE.search(text).group(0))
