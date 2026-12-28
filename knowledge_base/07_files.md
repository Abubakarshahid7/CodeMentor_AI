# File handling
## Opening files
Use open("notes.txt", "r") to open a file in read mode. The "w" mode writes to a file and truncates existing content; the "a" mode appends to the end.

## Context managers
The with open("notes.txt") as file: statement is a context manager. It automatically closes the file when the block finishes, including when an exception occurs.

## Reading and writing
The read() method returns file contents as a string in text mode. The write() method writes a string to a text file opened for writing or appending.
